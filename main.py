from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def save_time_energy_plot(summary: dict, mono_path: Path, output_path: Path) -> None:
    orig, sr = sf.read(mono_path)
    win = int(round(0.1 * sr))
    if win % 2 == 1:
        win += 1
    energies = []
    centers = []
    for start in range(0, len(orig) - win + 1, win):
        x = orig[start:start + win]
        centers.append((start + win / 2) / sr)
        energies.append(float(np.sum((x * np.hanning(win)) ** 2)))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(centers, energies, linewidth=1.0)
    ax.set_title('Энергия по времени (окна 0.1 с)')
    ax.set_xlabel('Время, с')
    ax.set_ylabel('Энергия')
    for row in summary['peak_energy_windows_top10'][:5]:
        ax.axvspan(row['time_start_s'], row['time_end_s'], alpha=0.2)
        ax.text(row['time_center_s'], max(energies) * 0.92, f"{row['time_center_s']:.1f}s", rotation=90, va='top', ha='center', fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def analyze_audio(input_audio: Path, output_dir: Path, copy_to_input_dir: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base_dir = output_dir.parent
    input_dir = base_dir / 'input_audio'
    input_dir.mkdir(exist_ok=True)

    if copy_to_input_dir:
        shutil.copy2(input_audio, input_dir / input_audio.name)

    mono_path = output_dir / 'mono_original.wav'
    filtered_path = output_dir / 'filtered_lowpass.wav'
    residual_path = output_dir / 'residual_noise.wav'

    run_cmd(['ffmpeg', '-y', '-i', str(input_audio), '-ac', '1', str(mono_path)])
    run_cmd(['ffmpeg', '-y', '-i', str(mono_path), '-af', 'lowpass=f=6000', str(filtered_path)])

    orig, sr = sf.read(mono_path)
    filt, sr2 = sf.read(filtered_path)
    assert sr == sr2
    minlen = min(len(orig), len(filt))
    orig = orig[:minlen]
    filt = filt[:minlen]
    residual = orig - filt
    sf.write(residual_path, residual, sr)

    src_data, _ = sf.read(input_audio)
    channels = 1 if src_data.ndim == 1 else src_data.shape[1]

    nz = np.where(np.abs(orig) > 1e-7)[0]
    first_nonzero = int(nz[0]) if len(nz) else len(orig)
    silence_duration = first_nonzero / sr
    noise_floor_rms = rms(orig[:first_nonzero])
    orig_rms = rms(orig)
    filt_rms = rms(filt)
    resid_rms = rms(residual)

    win = int(round(0.1 * sr))
    if win % 2 == 1:
        win += 1
    freqs = np.fft.rfftfreq(win, d=1 / sr)
    orig_high = 0.0
    filt_high = 0.0
    rows = []
    band_edges = np.arange(0, freqs[-1] + 50, 50)
    for start in range(0, len(orig) - win + 1, win):
        x = orig[start:start + win]
        xf = filt[start:start + win]
        X = np.abs(np.fft.rfft(x * np.hanning(win))) ** 2
        Xf = np.abs(np.fft.rfft(xf * np.hanning(win))) ** 2
        orig_high += float(X[freqs >= 8000].sum())
        filt_high += float(Xf[freqs >= 8000].sum())
        for b in range(len(band_edges) - 1):
            mask = (freqs >= band_edges[b]) & (freqs < band_edges[b + 1])
            if not np.any(mask):
                continue
            rows.append({
                'rank': None,
                'time_start_s': round(start / sr, 3),
                'time_end_s': round((start + win) / sr, 3),
                'time_center_s': round((start + win / 2) / sr, 3),
                'freq_start_hz': float(band_edges[b]),
                'freq_end_hz': float(band_edges[b + 1]),
                'energy': float(X[mask].sum()),
            })

    rows = sorted(rows, key=lambda x: x['energy'], reverse=True)[:10]
    for i, row in enumerate(rows, 1):
        row['rank'] = i

    with open(output_dir / 'high_energy_windows.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(output_dir / 'high_energy_windows.txt', 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(
                f"{row['rank']}. t={row['time_center_s']:.2f} c ({row['time_start_s']:.2f}-{row['time_end_s']:.2f}), "
                f"f={row['freq_start_hz']:.0f}-{row['freq_end_hz']:.0f} Гц, E={row['energy']:.6f}\n"
            )

    summary = {
        'source_file': input_audio.name,
        'sample_rate_hz': int(sr),
        'channels_original': int(channels),
        'analysis_signal': 'mono_average',
        'duration_s': round(len(orig) / sr, 3),
        'initial_silence_s': round(silence_duration, 3),
        'noise_floor_rms_initial_silence': noise_floor_rms,
        'original_rms': orig_rms,
        'filtered_rms': filt_rms,
        'residual_rms': resid_rms,
        'residual_to_original_rms_ratio': resid_rms / orig_rms if orig_rms > 0 else None,
        'high_band_reduction_percent_ge_8khz': 100 * (1 - filt_high / orig_high) if orig_high > 0 else 0.0,
        'filter': {'type': 'ffmpeg_lowpass', 'cutoff_hz': 6000},
        'stft_visualization': {'window': 'hann', 'tool': 'ffmpeg showspectrumpic'},
        'peak_energy_windows_top10': rows,
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    summary_lines = [
        'Лабораторная работа №9. Анализ шума',
        f"Источник: {summary['source_file']}",
        f"Частота дискретизации: {sr} Гц",
        f"Исходное число каналов: {channels}",
        'Для анализа использован сигнал: mono_average',
        f"Длительность: {summary['duration_s']:.3f} c",
        '',
        f"Начальная тишина: {summary['initial_silence_s']:.3f} c",
        f"RMS уровня тишины: {summary['noise_floor_rms_initial_silence']:.8f}",
        f"RMS исходного сигнала: {summary['original_rms']:.8f}",
        f"RMS после фильтрации: {summary['filtered_rms']:.8f}",
        f"RMS остаточного сигнала: {summary['residual_rms']:.8f}",
        f"Доля остатка относительно исходного RMS: {100 * summary['residual_to_original_rms_ratio']:.2f} %",
        f"Снижение энергии в диапазоне >= 8 кГц: {summary['high_band_reduction_percent_ge_8khz']:.2f} %",
        '',
        'Наиболее энергичные окна (Δt = 0.1 c, Δf = 50 Гц):'
    ]
    for row in rows:
        summary_lines.append(
            f"{row['rank']}. t={row['time_center_s']:.2f} c, время {row['time_start_s']:.2f}-{row['time_end_s']:.2f} c, "
            f"частота {row['freq_start_hz']:.0f}-{row['freq_end_hz']:.0f} Гц, E={row['energy']:.6f}"
        )
    (output_dir / 'summary.txt').write_text('\n'.join(summary_lines), encoding='utf-8')

    # Visualization with ffmpeg
    run_cmd(['ffmpeg', '-y', '-i', str(mono_path), '-lavfi', 'showspectrumpic=s=1400x800:legend=1:fscale=log', str(output_dir / 'original_spectrogram.png')])
    run_cmd(['ffmpeg', '-y', '-i', str(filtered_path), '-lavfi', 'showspectrumpic=s=1400x800:legend=1:fscale=log', str(output_dir / 'filtered_spectrogram.png')])
    run_cmd(['ffmpeg', '-y', '-i', str(residual_path), '-lavfi', 'showspectrumpic=s=1400x800:legend=1:fscale=log', str(output_dir / 'residual_spectrogram.png')])
    run_cmd(['ffmpeg', '-y', '-i', str(output_dir / 'original_spectrogram.png'), '-i', str(output_dir / 'filtered_spectrogram.png'), '-filter_complex', 'vstack=inputs=2', str(output_dir / 'spectrogram_comparison.png')])
    run_cmd(['ffmpeg', '-y', '-i', str(mono_path), '-lavfi', 'showwavespic=s=1400x250:colors=DodgerBlue', str(output_dir / 'waveform_original.png')])
    run_cmd(['ffmpeg', '-y', '-i', str(filtered_path), '-lavfi', 'showwavespic=s=1400x250:colors=DarkOrange', str(output_dir / 'waveform_filtered.png')])
    run_cmd(['ffmpeg', '-y', '-i', str(residual_path), '-lavfi', 'showwavespic=s=1400x250:colors=Gray', str(output_dir / 'waveform_residual.png')])
    run_cmd(['ffmpeg', '-y', '-i', str(output_dir / 'waveform_original.png'), '-i', str(output_dir / 'waveform_filtered.png'), '-i', str(output_dir / 'waveform_residual.png'), '-filter_complex', 'vstack=inputs=3', str(output_dir / 'waveform_comparison.png')])
    save_time_energy_plot(summary, mono_path, output_dir / 'time_energy_peaks.png')


def main() -> None:
    parser = argparse.ArgumentParser(description='ЛР9. Анализ шума аудиозаписи')
    parser.add_argument('input_audio', nargs='?', default='input_audio/guitar-sadness-free-movie-background-sound.wav')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--copy-input', action='store_true')
    args = parser.parse_args()
    analyze_audio(Path(args.input_audio), Path(args.output_dir), copy_to_input_dir=args.copy_input)


if __name__ == '__main__':
    main()
