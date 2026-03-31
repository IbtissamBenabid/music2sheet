"""
Audio processing pipeline:
1. Load + normalize audio with librosa
2. Transcribe notes with Basic Pitch (Spotify)
3. Convert to music21 Score → MusicXML + MIDI
4. Return note data as JSON for the frontend VexFlow renderer
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Callable, Optional


def process_audio(
    audio_path: str,
    job_id: str,
    results_dir: str,
    track_type: str = "mix",
    progress_cb: Optional[Callable] = None,
) -> dict:
    def progress(p, msg=""):
        if progress_cb:
            progress_cb(p, msg)
        print(f"[{job_id}] {p}% — {msg}")

    import librosa
    from basic_pitch.inference import predict
    import music21 as m21

    progress(5, "Detecting global tempo and key from full mix...")
    # ── Global Tempo & Key Detection ──────────────────────────────────────
    y_mix, sr_mix = librosa.load(audio_path, sr=22050, mono=True)
    duration = librosa.get_duration(y=y_mix, sr=sr_mix)
    tempo, beats = librosa.beat.beat_track(y=y_mix, sr=sr_mix)
    tempo = float(tempo) if not isinstance(tempo, float) else tempo
    quarter_duration = 60.0 / max(tempo, 1.0)
    progress(10, f"Tempo: {tempo:.0f} BPM.")

    chroma = librosa.feature.chroma_cqt(y=y_mix, sr=sr_mix)
    chroma_mean = chroma.mean(axis=1)
    key_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    detected_key = key_names[int(np.argmax(chroma_mean))]

    score = m21.stream.Score()

    # ── Separation Setup ──────────────────────────────────────────────────
    stems_to_process = {}
    
    if track_type == "mix":
        stems_to_process = {"Mix": audio_path}
    else:
        progress(15, "Demucs: Separating audio tracks (this takes a moment)...")
        import subprocess
        output_base = Path("uploads/separated")
        
        if track_type == "all":
            # Separate out 4 tracks, use vocals, bass, and other
            cmd = ["demucs", "-n", "htdemucs", "--out", str(output_base), audio_path]
            subprocess.run(cmd, check=True)
            base_name = Path(audio_path).stem
            stem_dir = output_base / "htdemucs" / base_name
            stems_to_process = {
                "Vocals": str(stem_dir / "vocals.wav"),
                "Bass": str(stem_dir / "bass.wav"),
                "Other": str(stem_dir / "other.wav") # We ignore drums for sheet music
            }
        else:
            # Separate only specific
            cmd = ["demucs", "-n", "htdemucs", "--two-stems", track_type, "--out", str(output_base), audio_path]
            if track_type != "vocals":
                cmd = ["demucs", "-n", "htdemucs", "--out", str(output_base), audio_path]
            subprocess.run(cmd, check=True)
            base_name = Path(audio_path).stem
            stems_to_process = {track_type.capitalize(): str(output_base / "htdemucs" / base_name / f"{track_type}.wav")}

    # ── Transcription Loop ────────────────────────────────────────────────
    parts_json = {}
    total_notes = 0
    total_stems = len(stems_to_process)
    
    for idx, (part_name, path) in enumerate(stems_to_process.items()):
        prog_base = 20 + (idx / total_stems) * 50
        progress(prog_base, f"Transcribing {part_name}...")
        
        # Verify stem exists
        if not os.path.exists(path):
            continue

        model_output, midi_data, note_events = predict(path)

        part = m21.stream.Part()
        part.id = part_name
        part.partName = part_name

        part.append(m21.meter.TimeSignature("4/4"))
        part.append(m21.key.Key(detected_key))
        part.append(m21.tempo.MetronomeMark(number=tempo))

        notes_json = []
        note_events_sorted = sorted(note_events, key=lambda x: x[0])
        chord_groups = []
        current_group = []
        current_group_start = None
        CHORD_THRESHOLD = 0.05 

        for start_time, end_time, pitch, amplitude, _ in note_events_sorted:
            if current_group_start is None:
                current_group_start = start_time
                current_group = [(start_time, end_time, pitch, amplitude)]
            elif abs(start_time - current_group_start) <= CHORD_THRESHOLD:
                current_group.append((start_time, end_time, pitch, amplitude))
            else:
                chord_groups.append(current_group)
                current_group = [(start_time, end_time, pitch, amplitude)]
                current_group_start = start_time
        if current_group:
            chord_groups.append(current_group)

        for i, group in enumerate(chord_groups):
            starts = [g[0] for g in group]
            ends = [g[1] for g in group]
            pitches = [g[2] for g in group]
            amplitudes = [g[3] for g in group]

            group_start = min(starts)
            if i + 1 < len(chord_groups):
                next_start = min([g[0] for g in chord_groups[i+1]])
                group_end = min(max(ends), next_start)
            else:
                group_end = max(ends)
                
            duration_sec = max(group_end - group_start, 0.05)
            duration_quarters = duration_sec / quarter_duration
            dur = snap_duration(duration_quarters)
            offset_quarters = round((group_start / quarter_duration) * 4) / 4.0

            if len(pitches) == 1:
                p = pitches[0]
                n = m21.note.Note()
                n.pitch.midi = p
                n.duration.quarterLength = dur
                n.volume.velocity = int(min(amplitudes[0] * 127, 127))
                part.insert(offset_quarters, n)
            else:
                pitches_m21 = []
                for p in pitches:
                    np_ = m21.pitch.Pitch()
                    np_.midi = p
                    pitches_m21.append(np_)
                c = m21.chord.Chord(pitches_m21)
                c.duration.quarterLength = dur
                part.insert(offset_quarters, c)

            for p, amp in zip(pitches, amplitudes):
                pitch_obj = m21.pitch.Pitch()
                pitch_obj.midi = p
                notes_json.append({
                    "midi": int(p),
                    "name": pitch_obj.name,
                    "octave": int(pitch_obj.octave) if pitch_obj.octave is not None else 4,
                    "nameWithOctave": pitch_obj.nameWithOctave,
                    "startTime": float(group_start),
                    "duration": float(duration_sec),
                    "offset": float(offset_quarters),
                    "quarterLength": float(dur),
                    "velocity": int(min(amp * 127, 127)),
                })

        score.insert(0, part)
        parts_json[part_name] = notes_json
        total_notes += len(notes_json)

    progress(80, "Score built. Exporting files…")

    # ── Export MusicXML ───────────────────────────────────────────────────
    xml_path = Path(results_dir) / f"{job_id}.xml"
    score.write("musicxml", fp=str(xml_path))

    # ── Export MIDI ───────────────────────────────────────────────────────
    mid_path = Path(results_dir) / f"{job_id}.mid"
    try:
        score.write("midi", fp=str(mid_path))
    except Exception:
        mid_path = None

    # ── Save notes JSON ───────────────────────────────────────────────────
    json_path = Path(results_dir) / f"{job_id}_notes.json"
    meta = {
        "tempo": tempo,
        "duration": duration,
        "key": detected_key,
        "noteCount": total_notes,
        "parts": parts_json, # we now return a dictionary of parts rather than flat list
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)

    progress(100, "Done!")

    return {
        "tempo": tempo,
        "duration": duration,
        "key": detected_key,
        "noteCount": total_notes,
        "hasMidi": mid_path is not None and Path(mid_path).exists(),
        "hasXml": xml_path.exists(),
    }


def snap_duration(q: float) -> float:
    """Snap a duration in quarter notes to the nearest standard value."""
    options = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    return min(options, key=lambda x: abs(x - q))
