// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com

mod convert;
mod music_detection;
mod normalization;
mod pcm_decode;
mod resample;
mod spectral_subtraction;

pub use convert::audio_to_mono;
pub use music_detection::filter_music_frames;
pub use normalization::normalize_v2;
pub(crate) use normalization::{normalize_v2_with_stats, rms_and_peak};
pub use pcm_decode::pcm_decode;
pub use resample::{resample, resample_stream_frame, StreamResampler};
pub use spectral_subtraction::{average_noise_spectrum, spectral_subtraction};
