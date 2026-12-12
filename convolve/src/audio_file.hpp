#pragma once

// Reading and writing of audio sample files:
//  - WAV (RIFF, RF64, BW64): PCM 8/16/24/32 bit, IEEE float 32/64 bit, any channel count,
//    plain and WAVE_FORMAT_EXTENSIBLE headers
//  - headerless ("raw") little-endian files, named like the sox file types:
//    s1..s4 (s8 s16 s24 s32, sb sw sl), u1..u4 (u8 u16 u24 u32, ub uw), f4 f8 (f32 f64, dbl)
// Samples are exchanged as double; integer formats are scaled to [-1, 1).

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace audio
{
  enum class Encoding : std::uint8_t
  {
    U8,
    S8,
    U16,
    S16,
    U24,
    S24,
    U32,
    S32,
    F32,
    F64
  };

  std::size_t             bytesPerSample(Encoding e) noexcept;
  bool                    isFloat(Encoding e) noexcept;
  std::string_view        name(Encoding e) noexcept;  // canonical name: u8 s16 ... f32 f64
  std::optional<Encoding> parseEncoding(std::string_view name) noexcept;

  enum class Container : std::uint8_t
  {
    Raw,
    Wav
  };

  struct FileType
  {
    Container container = Container::Raw;
    Encoding  encoding  = Encoding::F64;
  };

  // "wav" or one of the headerless encodings (WAV encoding is then F32)
  std::optional<FileType> parseFileType(std::string_view name) noexcept;

  struct Format
  {
    FileType      type;
    unsigned      channels   = 1;
    std::uint32_t sampleRate = 0;  // 0: unknown (headerless)
    std::uint64_t frames     = 0;

    std::string describe() const;
  };

  // Converts n samples between their file representation and double
  void          decode(Encoding e, std::byte const *src, double *dst, std::size_t n) noexcept;
  std::uint64_t encode(Encoding e, double const *src, std::byte *dst, std::size_t n, double gain,
                       double &peak) noexcept;  // returns # of clipped samples

  // Exact integer access (integer encodings only): values as stored, unsigned formats offset to signed,
  // e.g. s16 and u16 both give -32768..32767. encodeInt clips to the range of the encoding, returns the
  // # of clipped samples and updates peak (largest absolute value before clipping).
  unsigned      bitsPerSample(Encoding e) noexcept;
  void          decodeInt(Encoding e, std::byte const *src, std::int64_t *dst, std::size_t n) noexcept;
  std::uint64_t encodeInt(Encoding e, std::int64_t const *src, std::byte *dst, std::size_t n, std::uint64_t &peak) noexcept;

  struct FileCloser
  {
    void operator()(std::FILE *f) const noexcept
    {
      std::fclose(f);
    }
  };
  using File = std::unique_ptr<std::FILE, FileCloser>;

  class Reader
  {
   public:
    // type: forced file type (e.g. from -t). Otherwise WAV is detected from the file header,
    // else the type is taken from the file extension, else f8 is assumed.
    explicit Reader(std::filesystem::path const &path, std::optional<FileType> type = {});

    Format const &format() const noexcept
    {
      return format_;
    }

    // reads up to interleaved.size() / channels frames, returns # of frames read
    std::size_t read(std::span<double> interleaved);

    // reads all remaining frames, one vector per channel
    std::vector<std::vector<double>> readChannels();

    // integer versions, see decodeInt(); throw std::logic_error for float encodings
    std::size_t                            readInt(std::span<std::int64_t> interleaved);
    std::vector<std::vector<std::int64_t>> readChannelsInt();

   private:
    void parseWav(std::filesystem::path const &path);

    File                   file_;
    Format                 format_;
    std::uint64_t          remaining_ = 0;  // frames
    std::vector<std::byte> buffer_;
  };

  class Writer
  {
   public:
    // Writes exactly 'frames' frames of 'channels' interleaved channels.
    // For WAV output, type.encoding selects the sample encoding; RF64 is used beyond 4 GB.
    Writer(std::filesystem::path const &path, FileType type, unsigned channels, std::uint32_t sampleRate,
           std::uint64_t frames, double gain = 1.0);

    // writes interleaved.size() / channels frames, returns # of frames written
    std::size_t write(std::span<double const> interleaved);

    // integer version (integer encodings only, gain ignored), see encodeInt(); peakInt() is in LSB
    std::size_t writeInt(std::span<std::int64_t const> interleaved);

    // completes the file and checks for errors (throws)
    void close();

    double peak() const noexcept
    {
      return peak_;  // largest absolute output value (after gain), 1.0 = full scale
    }
    std::uint64_t clipped() const noexcept
    {
      return clipped_;  // # of samples clipped to the integer range
    }
    std::uint64_t peakInt() const noexcept
    {
      return peakInt_;
    }

   private:
    void writeWavHeader(std::uint32_t sampleRate);

    File                   file_;
    FileType               type_;
    unsigned               channels_;
    std::uint64_t          frames_;
    std::uint64_t          written_ = 0;
    double                 gain_;
    double                 peak_    = 0.0;
    std::uint64_t          clipped_ = 0;
    std::uint64_t          peakInt_ = 0;
    std::vector<std::byte> buffer_;
  };
}
