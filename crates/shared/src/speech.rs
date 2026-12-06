use std::pin::Pin;
use std::task::{Context, Poll};

use axum::http::StatusCode;
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use futures::Stream;
use serde::{Deserialize, Serialize};
use serde_json::json;
use utoipa::ToSchema;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct AudioSpec {
  pub channels: u16,
  pub sample_rate: u32,
}

impl AudioSpec {
  #[must_use]
  pub const fn new(channels: u16, sample_rate: u32) -> Self {
    Self {
      channels,
      sample_rate,
    }
  }
}

pub struct SpeechAudioStream {
  spec: AudioSpec,
  stream: Pin<Box<dyn Stream<Item = Result<Vec<f32>, crate::AppError>> + Send>>,
}

impl SpeechAudioStream {
  pub fn new<S>(spec: AudioSpec, stream: S) -> Self
  where
    S: Stream<Item = Result<Vec<f32>, crate::AppError>> + Send + 'static,
  {
    Self {
      spec,
      stream: Box::pin(stream),
    }
  }

  #[must_use]
  pub const fn spec(&self) -> AudioSpec {
    self.spec
  }
}

impl Stream for SpeechAudioStream {
  type Item = Result<Vec<f32>, crate::AppError>;

  fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
    self.get_mut().stream.as_mut().poll_next(cx)
  }
}

#[must_use]
pub fn pcm_bytes(samples: &[f32]) -> Vec<u8> {
  samples
    .iter()
    .flat_map(|sample| sample.to_le_bytes())
    .collect()
}

#[must_use]
pub fn wav_header(audio_spec: AudioSpec) -> Vec<u8> {
  let bytes_per_sample = 4_u32;
  let block_align = audio_spec.channels as u32 * bytes_per_sample;
  let byte_rate = audio_spec.sample_rate * block_align;
  let mut header = Vec::with_capacity(44);
  header.extend_from_slice(b"RIFF");
  header.extend_from_slice(&u32::MAX.to_le_bytes());
  header.extend_from_slice(b"WAVEfmt ");
  header.extend_from_slice(&16_u32.to_le_bytes());
  header.extend_from_slice(&3_u16.to_le_bytes());
  header.extend_from_slice(&audio_spec.channels.to_le_bytes());
  header.extend_from_slice(&audio_spec.sample_rate.to_le_bytes());
  header.extend_from_slice(&byte_rate.to_le_bytes());
  header.extend_from_slice(&(block_align as u16).to_le_bytes());
  header.extend_from_slice(&32_u16.to_le_bytes());
  header.extend_from_slice(b"data");
  header.extend_from_slice(&u32::MAX.to_le_bytes());
  header
}

/// Converts interleaved `f32` samples to mono 16-bit signed little-endian PCM.
///
/// Each frame is averaged into one sample, and samples outside `[-1.0, 1.0]` are clipped.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn pcm_s16le_mono_bytes(samples: &[f32], channels: u16) -> Vec<u8> {
  samples
    .chunks(usize::from(channels.max(1)))
    .flat_map(|frame| {
      let sample = frame.iter().sum::<f32>() / frame.len() as f32;
      ((sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16).to_le_bytes()
    })
    .collect()
}

/// The audio format of the response.
///
/// `ortts` does not encode compressed audio yet, so `mp3`, `opus`, `aac`, and `flac` return WAV.
#[derive(Debug, Clone, Copy, Default, Deserialize, Eq, PartialEq, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ResponseFormat {
  Mp3,
  Opus,
  Aac,
  Flac,
  /// 32-bit float WAV with the channels of the model.
  #[default]
  Wav,
  /// Raw mono 16-bit signed little-endian samples at 24 kHz, without a header.
  Pcm,
}

impl ResponseFormat {
  /// Returns the bytes that start the audio, or no bytes if the format has no header.
  #[must_use]
  pub fn header(self, audio_spec: AudioSpec) -> Vec<u8> {
    match self {
      Self::Pcm => Vec::new(),
      Self::Mp3 | Self::Opus | Self::Aac | Self::Flac | Self::Wav => wav_header(audio_spec),
    }
  }

  /// Encodes a chunk of interleaved samples.
  #[must_use]
  pub fn encode(self, audio_spec: AudioSpec, samples: &[f32]) -> Vec<u8> {
    match self {
      Self::Pcm => pcm_s16le_mono_bytes(samples, audio_spec.channels),
      Self::Mp3 | Self::Opus | Self::Aac | Self::Flac | Self::Wav => pcm_bytes(samples),
    }
  }
}

#[derive(Debug, Clone, Copy, Deserialize, Eq, PartialEq, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum StreamFormat {
  Audio,
  Sse,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct SpeechAudioDeltaEvent {
  #[serde(rename = "type")]
  pub event_type: String,
  pub audio: String,
}

impl SpeechAudioDeltaEvent {
  #[must_use]
  pub fn new(bytes: &[u8]) -> Self {
    Self {
      event_type: String::from("speech.audio.delta"),
      audio: BASE64.encode(bytes),
    }
  }
}

#[derive(Debug, Default, Serialize, ToSchema)]
pub struct SpeechUsage {
  pub input_tokens: u32,
  pub output_tokens: u32,
  pub total_tokens: u32,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct SpeechAudioDoneEvent {
  #[serde(rename = "type")]
  pub event_type: String,
  pub usage: SpeechUsage,
}

impl SpeechAudioDoneEvent {
  #[must_use]
  pub fn new() -> Self {
    Self {
      event_type: String::from("speech.audio.done"),
      usage: SpeechUsage::default(),
    }
  }
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(untagged)]
pub enum SpeechAudioStreamEvent {
  Delta(SpeechAudioDeltaEvent),
  Done(SpeechAudioDoneEvent),
}

/// Request body
#[derive(Debug, Deserialize, ToSchema)]
pub struct SpeechOptions {
  /// The text to generate audio for.
  pub input: String,
  /// One of the available TTS models, optionally with a language suffix.
  pub model: String,
  /// The voice to use, or a reference-audio path for voice-cloning models.
  pub voice: String, // TODO: instructions
  /// The audio format of the response. Defaults to `wav` when omitted.
  #[schema(default = "wav")]
  pub response_format: Option<ResponseFormat>,
  // TODO: speed
  /// The format to stream the audio in. Defaults to `audio` when omitted.
  #[schema(default = "audio")]
  pub stream_format: Option<StreamFormat>,
}

impl SpeechOptions {
  pub const MAX_INPUT_CHARS: usize = 4096;

  pub fn validate(&self) -> Result<(), crate::AppError> {
    if self.input.trim().is_empty() {
      return Err(crate::AppError::new(
        String::from("Input must not be empty"),
        String::from("invalid_request_error"),
        Some(StatusCode::BAD_REQUEST),
        Some(json!("input")),
        None,
      ));
    }
    if self.input.chars().count() > Self::MAX_INPUT_CHARS {
      return Err(crate::AppError::new(
        format!("Input must not exceed {} characters", Self::MAX_INPUT_CHARS),
        String::from("invalid_request_error"),
        Some(StatusCode::BAD_REQUEST),
        Some(json!("input")),
        None,
      ));
    }
    Ok(())
  }
}

#[derive(Debug, ToSchema)]
#[schema(value_type = String, format = Binary)]
#[allow(dead_code)]
/// OpenAPI schema marker for the binary audio response.
pub struct SpeechAudio(Vec<u8>);

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::{
    ResponseFormat, SpeechAudioDeltaEvent, SpeechAudioDoneEvent, SpeechOptions, StreamFormat,
    pcm_s16le_mono_bytes,
  };

  #[test]
  fn response_format_accepts_openai_values() {
    let options = |response_format| {
      serde_json::from_value::<SpeechOptions>(json!({
        "input": "hello",
        "model": "kokoro",
        "voice": "af_heart",
        "response_format": response_format
      }))
    };

    assert_eq!(options(json!(null)).unwrap().response_format, None);
    assert_eq!(
      options(json!("pcm")).unwrap().response_format,
      Some(ResponseFormat::Pcm)
    );
    assert_eq!(
      options(json!("wav")).unwrap().response_format,
      Some(ResponseFormat::Wav)
    );
    assert_eq!(
      options(json!("mp3")).unwrap().response_format,
      Some(ResponseFormat::Mp3)
    );
    assert!(options(json!("ogg")).is_err());
  }

  #[test]
  fn pcm_s16le_mono_bytes_averages_frames_and_clips() {
    assert_eq!(
      pcm_s16le_mono_bytes(&[0.5, 0.5, -1.0, -1.0, 2.0, 2.0, 0.25, -0.25], 2),
      [
        0x00, 0x40, // 0.5
        0x01, 0x80, // -1.0
        0xff, 0x7f, // 2.0, clipped to 1.0
        0x00, 0x00, // 0.0
      ]
    );
    assert_eq!(pcm_s16le_mono_bytes(&[-2.0], 1), [0x01, 0x80]);
  }

  #[test]
  fn stream_format_accepts_audio_and_sse() {
    let default_options: SpeechOptions = serde_json::from_value(json!({
      "input": "hello",
      "model": "kokoro",
      "voice": "af_heart"
    }))
    .unwrap();
    assert_eq!(default_options.stream_format, None);

    let audio_options: SpeechOptions = serde_json::from_value(json!({
      "input": "hello",
      "model": "kokoro",
      "voice": "af_heart",
      "stream_format": "audio"
    }))
    .unwrap();
    assert_eq!(audio_options.stream_format, Some(StreamFormat::Audio));

    let sse_options: SpeechOptions = serde_json::from_value(json!({
      "input": "hello",
      "model": "kokoro",
      "voice": "af_heart",
      "stream_format": "sse"
    }))
    .unwrap();
    assert_eq!(sse_options.stream_format, Some(StreamFormat::Sse));
  }

  #[test]
  fn speech_events_match_openai_shapes() {
    assert_eq!(
      serde_json::to_value(SpeechAudioDeltaEvent::new(&[0, 1, 2, 255])).unwrap(),
      json!({
        "type": "speech.audio.delta",
        "audio": "AAEC/w=="
      })
    );
    assert_eq!(
      serde_json::to_value(SpeechAudioDoneEvent::new()).unwrap(),
      json!({
        "type": "speech.audio.done",
        "usage": {
          "input_tokens": 0,
          "output_tokens": 0,
          "total_tokens": 0
        }
      })
    );
  }

  #[test]
  fn speech_options_reject_empty_and_overlong_input() {
    let mut options: SpeechOptions = serde_json::from_value(json!({
      "input": " ",
      "model": "kokoro",
      "voice": "af_heart"
    }))
    .unwrap();
    assert!(options.validate().is_err());

    options.input = "a".repeat(SpeechOptions::MAX_INPUT_CHARS + 1);
    assert!(options.validate().is_err());
  }
}
