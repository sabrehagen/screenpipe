// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com

/// Compute RMS and peak absolute amplitude of `audio` in a single pass.
pub(crate) fn rms_and_peak(audio: &[f32]) -> (f32, f32) {
    if audio.is_empty() {
        return (0.0, 0.0);
    }

    let mut sum_sq = 0.0f32;
    let mut peak = 0.0f32;
    for &sample in audio {
        sum_sq += sample * sample;
        peak = peak.max(sample.abs());
    }

    ((sum_sq / audio.len() as f32).sqrt(), peak)
}

/// Normalizes audio samples using precomputed `(rms, peak)` so callers that
/// already measured chunk energy (e.g. for silence gating) avoid a second pass.
pub(crate) fn normalize_v2_with_stats(audio: &[f32], rms: f32, peak: f32) -> Vec<f32> {
    const TARGET_RMS: f32 = 0.2;
    const TARGET_PEAK: f32 = 0.95;

    if audio.is_empty() {
        return Vec::new();
    }

    // Return the original audio if it's completely silent
    if rms.abs() < f32::EPSILON || peak.abs() < f32::EPSILON {
        return audio.to_vec();
    }

    let rms_scaling = TARGET_RMS / rms;
    let peak_scaling = TARGET_PEAK / peak;
    let scaling_factor = rms_scaling.min(peak_scaling);

    audio
        .iter()
        .map(|&sample| sample * scaling_factor)
        .collect()
}

/// Normalizes audio samples to target RMS and peak levels while preserving dynamics.
///
/// # Arguments
/// * `audio` - Slice of audio samples in the range [-1.0, 1.0]
///
/// # Returns
/// * `Vec<f32>` - Normalized audio samples
///
/// The function normalizes audio by:
/// 1. Computing RMS (Root Mean Square) and peak values
/// 2. Calculating scaling factors to reach target levels
/// 3. Applying the minimum of RMS and peak scaling to preserve dynamics
pub fn normalize_v2(audio: &[f32]) -> Vec<f32> {
    let (rms, peak) = rms_and_peak(audio);
    normalize_v2_with_stats(audio, rms, peak)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_v2_handles_empty_and_silence() {
        assert!(normalize_v2(&[]).is_empty());
        assert_eq!(rms_and_peak(&[]), (0.0, 0.0));

        let silent = vec![0.0f32; 1024];
        assert_eq!(normalize_v2(&silent), silent);
    }

    #[test]
    fn normalize_v2_with_stats_matches_normalize_v2() {
        let mut quiet_burst = vec![0.0f32; 16_000];
        for (i, sample) in quiet_burst[4000..6000].iter_mut().enumerate() {
            *sample = 0.002 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin();
        }
        let (rms, peak) = rms_and_peak(&quiet_burst);
        let direct = normalize_v2(&quiet_burst);
        let via_stats = normalize_v2_with_stats(&quiet_burst, rms, peak);
        assert_eq!(direct, via_stats);

        // 1/8-duty sine burst: rms_scaling (0.2 / 0.0005 = 400) < peak_scaling (0.95 / 0.002 = 475),
        // so normalization reaches TARGET_RMS (0.2) with peak ~0.80.
        let (norm_rms, norm_peak) = rms_and_peak(&direct);
        assert!((norm_rms - 0.2).abs() < 1e-3, "rms={norm_rms}");
        assert!(norm_peak > 0.75 && norm_peak <= 0.9501, "peak={norm_peak}");
    }
}
