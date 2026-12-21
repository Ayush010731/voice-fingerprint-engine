import os
import json
import typer
from rich.console import Console
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.panel import Panel

from engine.database import VoiceprintDB
from engine.diarizer import SpeakerDiarizer
from engine.embedder import VoiceEmbedder
from engine.matcher import VoiceMatcher

app = typer.Typer(help="Self-Improving Speaker Diarization & Voice Fingerprinting CLI")
console = Console()


def format_time(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:05.2f}"


@app.command()
def process(
    audio_path: str = typer.Argument(..., help="Path to meeting audio file (.wav, .mp3, .m4a, .flac)"),
    min_speakers: int = typer.Option(1, "--min", "-m", help="Minimum expected speakers"),
    max_speakers: int = typer.Option(10, "--max", "-M", help="Maximum expected speakers"),
    high_thresh: float = typer.Option(0.75, "--high", help="Auto-match confidence threshold (0.0 - 1.0)"),
    low_thresh: float = typer.Option(0.52, "--low", help="Unsure human-check threshold (0.0 - 1.0)"),
    save_json: bool = typer.Option(True, "--json/--no-json", help="Save diarized output to JSON"),
):
    """
    Process a meeting recording: diarize speakers, auto-tag known voices with confidence scores,
    and improve accuracy via human verification for unsure/unknown voices.
    """
    if not os.path.exists(audio_path):
        console.print(f"[bold red]Error:[/bold red] File not found: {audio_path}")
        raise typer.Exit(code=1)

    console.print(Panel.fit(f"[bold cyan]Voice Fingerprinting Engine[/bold cyan]\nProcessing: [yellow]{audio_path}[/yellow]"))

    db = VoiceprintDB()
    matcher = VoiceMatcher(db, high_threshold=high_thresh, low_threshold=low_thresh)

    with console.status("[bold green]Step 1/3: Running speaker diarization (pyannote)..."):
        diarizer = SpeakerDiarizer(min_speakers=min_speakers, max_speakers=max_speakers)
        timeline, speaker_segments = diarizer.diarize(audio_path)

    if not speaker_segments:
        console.print("[yellow]No clear speech segments detected in the audio.[/yellow]")
        raise typer.Exit()

    with console.status("[bold green]Step 2/3: Extracting clean non-overlapping voiceprints (ECAPA-TDNN)..."):
        embedder = VoiceEmbedder()
        speaker_embeddings = embedder.extract_all_embeddings(audio_path, speaker_segments)

    console.print(f"\n[bold]Detected {len(speaker_segments)} speaker(s). Matching against {len(db.list_names())} saved voiceprint(s)...[/bold]\n")

    resolved_names = {}
    summary_rows = []

    for raw_id, segs in speaker_segments.items():
        total_dur = round(sum(end - start for start, end in segs), 1)
        longest_seg = max(segs, key=lambda x: x[1] - x[0])
        sample_ts = f"{format_time(longest_seg[0])} - {format_time(longest_seg[1])}"

        if raw_id not in speaker_embeddings:
            console.print(f"[dim]{raw_id} ({total_dur}s) — Speech too short/overlapped for fingerprint. Keeping raw tag.[/dim]")
            resolved_names[raw_id] = raw_id
            summary_rows.append((raw_id, raw_id, "N/A", "TOO_SHORT"))
            continue

        emb = speaker_embeddings[raw_id]
        match_name, confidence, status = matcher.match(emb)

        if status == "AUTO_MATCH":
            console.print(
                f"[bold green]✔ AUTO-TAGGED:[/bold green] {raw_id} -> [bold cyan]{match_name}[/bold cyan] "
                f"(Confidence: [green]{confidence}%[/green] | Best clip: {sample_ts})"
            )
            matcher.learn(match_name, emb, is_human_verified=False)
            resolved_names[raw_id] = match_name
            summary_rows.append((raw_id, match_name, f"{confidence}%", "AUTO_MATCH (Reinforced)"))

        elif status == "UNSURE":
            console.print(
                f"\n[bold yellow]? UNSURE MATCH:[/bold yellow] {raw_id} (Best clip: {sample_ts}, total {total_dur}s) "
                f"looks like [bold cyan]{match_name}[/bold cyan] (Confidence: [yellow]{confidence}%[/yellow])."
            )
            is_correct = Confirm.ask(f"Is {raw_id} actually [bold]{match_name}[/bold]?", default=True)
            if is_correct:
                final_name = match_name
            else:
                known = db.list_names()
                hint = f" (Known: {', '.join(known)})" if known else ""
                final_name = Prompt.ask(f"Enter speaker's real name{hint} or press Enter to skip", default=raw_id)

            if final_name != raw_id:
                matcher.learn(final_name, emb, is_human_verified=True)
                console.print(f"[green]↳ Voiceprint updated for {final_name}![/green]")
            resolved_names[raw_id] = final_name
            summary_rows.append((raw_id, final_name, f"{confidence}%", "HUMAN_VERIFIED"))

        else:
            console.print(
                f"\n[bold magenta]+ NEW / UNKNOWN SPEAKER:[/bold magenta] {raw_id} "
                f"(Best clip: {sample_ts}, total {total_dur}s | Best match: {match_name or 'None'} at {confidence}%)"
            )
            known = db.list_names()
            hint = f" [Known: {', '.join(known)}]" if known else ""
            final_name = Prompt.ask(f"Tag this speaker's name{hint} (or press Enter to skip)", default=raw_id)

            if final_name != raw_id:
                matcher.learn(final_name, emb, is_human_verified=True)
                console.print(f"[green]↳ New voiceprint saved for {final_name}![/green]")
            resolved_names[raw_id] = final_name
            summary_rows.append((raw_id, final_name, f"{confidence}%", "NEW_ENROLLED" if final_name != raw_id else "SKIPPED"))

    table = Table(title="\nSpeaker Identification Summary", show_header=True, header_style="bold magenta")
    table.add_column("Raw ID", style="dim")
    table.add_column("Assigned Tag", style="bold cyan")
    table.add_column("Confidence", justify="right")
    table.add_column("Action / Status")

    for row in summary_rows:
        table.add_row(*row)
    console.print(table)

    console.print("\n[bold underline]Meeting Speaker Timeline:[/bold underline]")
    tagged_timeline = []
    for start, end, raw_id in timeline:
        tag = resolved_names.get(raw_id, raw_id)
        console.print(f"[{format_time(start)} -> {format_time(end)}] [bold]{tag}[/bold]")
        tagged_timeline.append({
            "start": start,
            "end": end,
            "speaker": tag,
            "raw_id": raw_id,
        })

    if save_json:
        out_path = os.path.splitext(audio_path)[0] + "_tagged.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(tagged_timeline, f, indent=2)
        console.print(f"\n[dim]Tagged timeline saved to: {out_path}[/dim]")


@app.command()
def speakers():
    """List all enrolled speakers and how many voice samples have trained their fingerprint."""
    db = VoiceprintDB()
    all_speakers = db.get_all_speakers()

    if not all_speakers:
        console.print("[yellow]No voiceprints stored yet. Run 'python cli.py process <audio>' first.[/yellow]")
        return

    table = Table(title="Stored Voiceprints", show_header=True, header_style="bold cyan")
    table.add_column("Speaker Name", style="bold")
    table.add_column("Samples Trained", justify="right")
    table.add_column("Last Updated")

    for name, info in all_speakers.items():
        table.add_row(name, str(info["sample_count"]), info["last_updated"][:19].replace("T", " "))

    console.print(table)


@app.command()
def reset():
    """Clear all saved voiceprints from the database."""
    if Confirm.ask("[bold red]Are you sure you want to delete all saved voiceprints?[/bold red]"):
        db = VoiceprintDB()
        db.reset()
        console.print("[green]Voiceprint database cleared.[/green]")


if __name__ == "__main__":
    app()