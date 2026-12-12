#include "audio_file.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <utility>

namespace audio
{
  namespace
  {
    // ---------- sample conversion ----------

    template <unsigned N>
    std::uint64_t loadLE(std::byte const *p) noexcept
    {
      std::uint64_t v = 0;
      for (unsigned i = 0; i < N; ++i)
        v |= std::to_integer<std::uint64_t>(p[i]) << (8 * i);
      return v;
    }

    template <unsigned N>
    void storeLE(std::byte *p, std::uint64_t v) noexcept
    {
      for (unsigned i = 0; i < N; ++i)
        p[i] = static_cast<std::byte>(v >> (8 * i));
    }

    template <unsigned N, bool Signed>
    void rawDecode(std::byte const *src, std::int64_t *dst, std::size_t n) noexcept
    {
      constexpr unsigned     shift = 64 - 8 * N;
      constexpr std::int64_t half  = std::int64_t { 1 } << (8 * N - 1);
      for (std::size_t i = 0; i < n; ++i)
      {
        std::uint64_t const u = loadLE<N>(src + i * N);
        dst[i]                = Signed ? static_cast<std::int64_t>(u << shift) >> shift : static_cast<std::int64_t>(u) - half;
      }
    }

    template <unsigned N, bool Signed>
    std::uint64_t rawEncode(std::int64_t const *src, std::byte *dst, std::size_t n, std::uint64_t &peak) noexcept
    {
      constexpr std::int64_t half    = std::int64_t { 1 } << (8 * N - 1);
      std::uint64_t          clipped = 0;
      std::uint64_t          pk      = peak;
      for (std::size_t i = 0; i < n; ++i)
      {
        std::int64_t v = src[i];
        pk             = std::max(pk, v < 0 ? std::uint64_t(0) - static_cast<std::uint64_t>(v) : static_cast<std::uint64_t>(v));
        if (v >= half)
        {
          v = half - 1;
          ++clipped;
        }
        else if (v < -half)
        {
          v = -half;
          ++clipped;
        }
        storeLE<N>(dst + i * N, static_cast<std::uint64_t>(v + (Signed ? 0 : half)));
      }
      peak = pk;
      return clipped;
    }

    template <unsigned N, bool Signed>
    void decodeInt(std::byte const *src, double *dst, std::size_t n) noexcept
    {
      constexpr unsigned     shift = 64 - 8 * N;
      constexpr std::int64_t half  = std::int64_t { 1 } << (8 * N - 1);
      constexpr double       scale = 1.0 / static_cast<double>(half);
      for (std::size_t i = 0; i < n; ++i)
      {
        std::uint64_t const u = loadLE<N>(src + i * N);
        std::int64_t const  v = Signed ? static_cast<std::int64_t>(u << shift) >> shift : static_cast<std::int64_t>(u) - half;
        dst[i]                = static_cast<double>(v) * scale;
      }
    }

    template <unsigned N, bool Signed>
    std::uint64_t encodeInt(double const *src, std::byte *dst, std::size_t n, double gain, double &peak) noexcept
    {
      constexpr std::int64_t half    = std::int64_t { 1 } << (8 * N - 1);
      constexpr double       scale   = static_cast<double>(half);
      std::uint64_t          clipped = 0;
      double                 pk      = peak;
      for (std::size_t i = 0; i < n; ++i)
      {
        double const x = src[i] * gain;
        pk             = std::max(pk, std::abs(x));
        double v       = std::nearbyint(x * scale);
        if (v >= scale)
        {
          v = scale - 1;
          ++clipped;
        }
        else if (v < -scale)
        {
          v = -scale;
          ++clipped;
        }
        else if (std::isnan(v))
          v = 0;
        std::int64_t const iv = static_cast<std::int64_t>(v) + (Signed ? 0 : half);
        storeLE<N>(dst + i * N, static_cast<std::uint64_t>(iv));
      }
      peak = pk;
      return clipped;
    }

    template <class T>
    void decodeFloat(std::byte const *src, double *dst, std::size_t n) noexcept
    {
      using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
      for (std::size_t i = 0; i < n; ++i)
        dst[i] = std::bit_cast<T>(static_cast<U>(loadLE<sizeof(T)>(src + i * sizeof(T))));
    }

    template <class T>
    std::uint64_t encodeFloat(double const *src, std::byte *dst, std::size_t n, double gain, double &peak) noexcept
    {
      using U   = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
      double pk = peak;
      for (std::size_t i = 0; i < n; ++i)
      {
        double const x = src[i] * gain;
        pk             = std::max(pk, std::abs(x));
        storeLE<sizeof(T)>(dst + i * sizeof(T), std::bit_cast<U>(static_cast<T>(x)));
      }
      peak = pk;
      return 0;
    }

    // ---------- names ----------

    struct NamedEncoding
    {
      std::string_view name;
      Encoding         encoding;
    };

    // first entry per encoding is the canonical name
    constexpr std::array kEncodingNames {
      NamedEncoding { "u8", Encoding::U8 },
      NamedEncoding { "u1", Encoding::U8 },
      NamedEncoding { "ub", Encoding::U8 },
      NamedEncoding { "s8", Encoding::S8 },
      NamedEncoding { "s1", Encoding::S8 },
      NamedEncoding { "sb", Encoding::S8 },
      NamedEncoding { "u16", Encoding::U16 },
      NamedEncoding { "u2", Encoding::U16 },
      NamedEncoding { "uw", Encoding::U16 },
      NamedEncoding { "s16", Encoding::S16 },
      NamedEncoding { "s2", Encoding::S16 },
      NamedEncoding { "sw", Encoding::S16 },
      NamedEncoding { "u24", Encoding::U24 },
      NamedEncoding { "u3", Encoding::U24 },
      NamedEncoding { "s24", Encoding::S24 },
      NamedEncoding { "s3", Encoding::S24 },
      NamedEncoding { "u32", Encoding::U32 },
      NamedEncoding { "u4", Encoding::U32 },
      NamedEncoding { "s32", Encoding::S32 },
      NamedEncoding { "s4", Encoding::S32 },
      NamedEncoding { "sl", Encoding::S32 },
      NamedEncoding { "f32", Encoding::F32 },
      NamedEncoding { "f4", Encoding::F32 },
      NamedEncoding { "f64", Encoding::F64 },
      NamedEncoding { "f8", Encoding::F64 },
      NamedEncoding { "dbl", Encoding::F64 },
    };

    std::string lower(std::string_view s)
    {
      std::string r(s);
      std::ranges::transform(r, r.begin(), [](unsigned char c)
                             { return static_cast<char>(std::tolower(c)); });
      return r;
    }

    // ---------- WAV ----------

    constexpr std::uint16_t kFormatPcm        = 1;
    constexpr std::uint16_t kFormatFloat      = 3;
    constexpr std::uint16_t kFormatExtensible = 0xFFFE;
    constexpr std::uint32_t kMax32            = 0xFFFFFFFF;

    // KSDATAFORMAT_SUBTYPE_xxx GUIDs share everything but the first two bytes (the format tag)
    constexpr std::array<std::uint8_t, 14> kGuidTail { 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80,
                                                       0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71 };

    bool isId(std::byte const *p, char const (&id)[5]) noexcept
    {
      return std::memcmp(p, id, 4) == 0;
    }

    bool isWavHeader(std::span<std::byte const, 12> h) noexcept
    {
      return (isId(h.data(), "RIFF") || isId(h.data(), "RF64") || isId(h.data(), "BW64")) && isId(h.data() + 8, "WAVE");
    }

    struct ByteWriter
    {
      std::vector<std::byte> bytes;

      template <unsigned N>
      void put(std::uint64_t v)
      {
        bytes.resize(bytes.size() + N);
        storeLE<N>(bytes.data() + bytes.size() - N, v);
      }
      void id(char const (&s)[5])
      {
        for (int i = 0; i < 4; ++i)
          bytes.push_back(static_cast<std::byte>(s[i]));
      }
    };

    [[noreturn]] void fail(std::filesystem::path const &path, std::string_view what)
    {
      throw std::runtime_error(std::format("'{}': {}", path.string(), what));
    }
  }

  // ---------- encodings ----------

  std::size_t bytesPerSample(Encoding e) noexcept
  {
    switch (e)
    {
      case Encoding::U8:
      case Encoding::S8:
        return 1;
      case Encoding::U16:
      case Encoding::S16:
        return 2;
      case Encoding::U24:
      case Encoding::S24:
        return 3;
      case Encoding::U32:
      case Encoding::S32:
      case Encoding::F32:
        return 4;
      case Encoding::F64:
        return 8;
    }
    return 0;
  }

  bool isFloat(Encoding e) noexcept
  {
    return e == Encoding::F32 || e == Encoding::F64;
  }

  std::string_view name(Encoding e) noexcept
  {
    for (auto const &n : kEncodingNames)
      if (n.encoding == e)
        return n.name;
    return "?";
  }

  std::optional<Encoding> parseEncoding(std::string_view s) noexcept
  {
    for (auto const &n : kEncodingNames)
      if (n.name == s)
        return n.encoding;
    return std::nullopt;
  }

  std::optional<FileType> parseFileType(std::string_view s) noexcept
  {
    if (s == "wav" || s == "wave")
      return FileType { Container::Wav, Encoding::F32 };
    if (auto const e = parseEncoding(s))
      return FileType { Container::Raw, *e };
    return std::nullopt;
  }

  std::string Format::describe() const
  {
    std::string s = std::format("{} {}, {} ch", type.container == Container::Wav ? "WAV" : "raw", name(type.encoding), channels);
    if (sampleRate)
      s += std::format(", {} Hz, {} frames ({:.2f} s)", sampleRate, frames, static_cast<double>(frames) / sampleRate);
    else
      s += std::format(", {} frames", frames);
    return s;
  }

  void decode(Encoding e, std::byte const *src, double *dst, std::size_t n) noexcept
  {
    switch (e)
    {
      case Encoding::U8:
        return decodeInt<1, false>(src, dst, n);
      case Encoding::S8:
        return decodeInt<1, true>(src, dst, n);
      case Encoding::U16:
        return decodeInt<2, false>(src, dst, n);
      case Encoding::S16:
        return decodeInt<2, true>(src, dst, n);
      case Encoding::U24:
        return decodeInt<3, false>(src, dst, n);
      case Encoding::S24:
        return decodeInt<3, true>(src, dst, n);
      case Encoding::U32:
        return decodeInt<4, false>(src, dst, n);
      case Encoding::S32:
        return decodeInt<4, true>(src, dst, n);
      case Encoding::F32:
        return decodeFloat<float>(src, dst, n);
      case Encoding::F64:
        return decodeFloat<double>(src, dst, n);
    }
  }

  std::uint64_t encode(Encoding e, double const *src, std::byte *dst, std::size_t n, double gain, double &peak) noexcept
  {
    switch (e)
    {
      case Encoding::U8:
        return encodeInt<1, false>(src, dst, n, gain, peak);
      case Encoding::S8:
        return encodeInt<1, true>(src, dst, n, gain, peak);
      case Encoding::U16:
        return encodeInt<2, false>(src, dst, n, gain, peak);
      case Encoding::S16:
        return encodeInt<2, true>(src, dst, n, gain, peak);
      case Encoding::U24:
        return encodeInt<3, false>(src, dst, n, gain, peak);
      case Encoding::S24:
        return encodeInt<3, true>(src, dst, n, gain, peak);
      case Encoding::U32:
        return encodeInt<4, false>(src, dst, n, gain, peak);
      case Encoding::S32:
        return encodeInt<4, true>(src, dst, n, gain, peak);
      case Encoding::F32:
        return encodeFloat<float>(src, dst, n, gain, peak);
      case Encoding::F64:
        return encodeFloat<double>(src, dst, n, gain, peak);
    }
    return 0;
  }

  unsigned bitsPerSample(Encoding e) noexcept
  {
    return 8 * static_cast<unsigned>(bytesPerSample(e));
  }

  void decodeInt(Encoding e, std::byte const *src, std::int64_t *dst, std::size_t n) noexcept
  {
    switch (e)
    {
      case Encoding::U8:
        return rawDecode<1, false>(src, dst, n);
      case Encoding::S8:
        return rawDecode<1, true>(src, dst, n);
      case Encoding::U16:
        return rawDecode<2, false>(src, dst, n);
      case Encoding::S16:
        return rawDecode<2, true>(src, dst, n);
      case Encoding::U24:
        return rawDecode<3, false>(src, dst, n);
      case Encoding::S24:
        return rawDecode<3, true>(src, dst, n);
      case Encoding::U32:
        return rawDecode<4, false>(src, dst, n);
      case Encoding::S32:
        return rawDecode<4, true>(src, dst, n);
      case Encoding::F32:
      case Encoding::F64:
        std::fill_n(dst, n, 0);
        return;
    }
  }

  std::uint64_t encodeInt(Encoding e, std::int64_t const *src, std::byte *dst, std::size_t n, std::uint64_t &peak) noexcept
  {
    switch (e)
    {
      case Encoding::U8:
        return rawEncode<1, false>(src, dst, n, peak);
      case Encoding::S8:
        return rawEncode<1, true>(src, dst, n, peak);
      case Encoding::U16:
        return rawEncode<2, false>(src, dst, n, peak);
      case Encoding::S16:
        return rawEncode<2, true>(src, dst, n, peak);
      case Encoding::U24:
        return rawEncode<3, false>(src, dst, n, peak);
      case Encoding::S24:
        return rawEncode<3, true>(src, dst, n, peak);
      case Encoding::U32:
        return rawEncode<4, false>(src, dst, n, peak);
      case Encoding::S32:
        return rawEncode<4, true>(src, dst, n, peak);
      case Encoding::F32:
      case Encoding::F64:
        return 0;
    }
    return 0;
  }

  // ---------- Reader ----------

  Reader::Reader(std::filesystem::path const &path, std::optional<FileType> type)
  {
    std::error_code ec;
    auto const      fileSize = std::filesystem::file_size(path, ec);
    if (ec)
      fail(path, std::format("cannot open ({})", ec.message()));
    file_.reset(std::fopen(path.c_str(), "rb"));
    if (!file_)
      fail(path, "cannot open");

    if (!type)
    {
      std::array<std::byte, 12> head {};
      bool const                wav = std::fread(head.data(), 1, head.size(), file_.get()) == head.size() && isWavHeader(head);
      std::rewind(file_.get());
      if (wav)
        type = FileType { Container::Wav, Encoding::F32 };
      else
        type = parseFileType(lower(path.extension().string()).substr(path.has_extension() ? 1 : 0)).value_or(FileType {});
    }
    format_.type = *type;

    if (format_.type.container == Container::Wav)
      parseWav(path);
    else
    {
      std::size_t const bytes = bytesPerSample(format_.type.encoding);
      if (fileSize == 0 || fileSize % bytes != 0)
        fail(path, std::format("file size {} bytes is not a positive multiple of {} ({})", fileSize, bytes, name(format_.type.encoding)));
      format_.frames = fileSize / bytes;
    }
    if (format_.frames == 0)
      fail(path, "contains no audio");
    remaining_ = format_.frames;
  }

  void Reader::parseWav(std::filesystem::path const &path)
  {
    std::FILE *const f         = file_.get();
    auto const       readExact = [&](void *dst, std::size_t n)
    {
      if (std::fread(dst, 1, n, f) != n)
        fail(path, "truncated WAV header");
    };

    std::array<std::byte, 12> head;
    readExact(head.data(), head.size());
    if (!isWavHeader(head))
      fail(path, "not a WAV file");
    bool const rf64 = !isId(head.data(), "RIFF");

    std::optional<std::uint64_t> ds64DataSize;
    bool                         haveFmt = false;
    std::uint16_t                tag = 0, channels = 0, blockAlign = 0;
    std::uint32_t                rate = 0;
    while (true)
    {
      std::array<std::byte, 8> ch;
      if (std::fread(ch.data(), 1, ch.size(), f) != ch.size())
        fail(path, "no data chunk found");
      std::uint32_t const size = static_cast<std::uint32_t>(loadLE<4>(ch.data() + 4));

      if (isId(ch.data(), "fmt "))
      {
        if (size < 16)
          fail(path, "invalid fmt chunk");
        std::array<std::byte, 40> fmt {};
        std::size_t const         n = std::min<std::size_t>(size, fmt.size());
        readExact(fmt.data(), n);
        tag        = static_cast<std::uint16_t>(loadLE<2>(&fmt[0]));
        channels   = static_cast<std::uint16_t>(loadLE<2>(&fmt[2]));
        rate       = static_cast<std::uint32_t>(loadLE<4>(&fmt[4]));
        blockAlign = static_cast<std::uint16_t>(loadLE<2>(&fmt[12]));
        if (tag == kFormatExtensible)
        {
          if (n < 40 || !std::equal(kGuidTail.begin(), kGuidTail.end(), &fmt[26], [](std::uint8_t a, std::byte b)
                                    { return std::byte { a } == b; }))
            fail(path, "unsupported WAVE_FORMAT_EXTENSIBLE sub-format");
          tag = static_cast<std::uint16_t>(loadLE<2>(&fmt[24]));
        }
        haveFmt = true;
        std::fseek(f, static_cast<long>(size - n + (size & 1)), SEEK_CUR);
      }
      else if (isId(ch.data(), "ds64") && rf64)
      {
        std::array<std::byte, 16> ds {};
        std::size_t const         n = std::min<std::size_t>(size, ds.size());
        readExact(ds.data(), n);
        if (n == ds.size())
          ds64DataSize = loadLE<8>(&ds[8]);
        std::fseek(f, static_cast<long>(size - n + (size & 1)), SEEK_CUR);
      }
      else if (isId(ch.data(), "data"))
      {
        if (!haveFmt)
          fail(path, "data chunk before fmt chunk");
        std::uint64_t const offset    = static_cast<std::uint64_t>(std::ftell(f));
        std::uint64_t const available = std::filesystem::file_size(path) - offset;
        std::uint64_t       dataSize  = size;
        if (rf64 && size == kMax32 && ds64DataSize)
          dataSize = *ds64DataSize;
        else if (size == 0 || size == kMax32)  // written by a streaming encoder: up to end of file
          dataSize = available;
        dataSize = std::min(dataSize, available);

        if (channels == 0 || blockAlign == 0 || blockAlign % channels != 0)
          fail(path, "invalid fmt chunk");
        std::size_t const bytes = blockAlign / channels;
        Encoding          enc;
        if (tag == kFormatPcm && bytes >= 1 && bytes <= 4)
          enc = std::array { Encoding::U8, Encoding::S16, Encoding::S24, Encoding::S32 }[bytes - 1];
        else if (tag == kFormatFloat && (bytes == 4 || bytes == 8))
          enc = bytes == 4 ? Encoding::F32 : Encoding::F64;
        else
          fail(path, std::format("unsupported WAV sample format (format tag {:#06x}, {} bytes per sample)", tag, bytes));

        format_.type.encoding = enc;
        format_.channels      = channels;
        format_.sampleRate    = rate;
        format_.frames        = dataSize / blockAlign;
        return;
      }
      else if (std::fseek(f, static_cast<long>(size + (size & 1)), SEEK_CUR) != 0)
        fail(path, "no data chunk found");
    }
  }

  std::size_t Reader::read(std::span<double> interleaved)
  {
    std::size_t const frames = static_cast<std::size_t>(std::min<std::uint64_t>(remaining_, interleaved.size() / format_.channels));
    std::size_t const n      = frames * format_.channels;
    std::size_t const bytes  = bytesPerSample(format_.type.encoding);
    buffer_.resize(n * bytes);
    std::size_t const got = std::fread(buffer_.data(), bytes * format_.channels, frames, file_.get());
    decode(format_.type.encoding, buffer_.data(), interleaved.data(), got * format_.channels);
    remaining_ -= got;
    return got;
  }

  std::size_t Reader::readInt(std::span<std::int64_t> interleaved)
  {
    if (isFloat(format_.type.encoding))
      throw std::logic_error("integer read from a float file");
    std::size_t const frames = static_cast<std::size_t>(std::min<std::uint64_t>(remaining_, interleaved.size() / format_.channels));
    std::size_t const bytes  = bytesPerSample(format_.type.encoding);
    buffer_.resize(frames * format_.channels * bytes);
    std::size_t const got = std::fread(buffer_.data(), bytes * format_.channels, frames, file_.get());
    decodeInt(format_.type.encoding, buffer_.data(), interleaved.data(), got * format_.channels);
    remaining_ -= got;
    return got;
  }

  std::vector<std::vector<std::int64_t>> Reader::readChannelsInt()
  {
    std::size_t const         frames = static_cast<std::size_t>(remaining_);
    unsigned const            C      = format_.channels;
    std::vector<std::int64_t> all(frames * C);
    if (readInt(all) != frames)
      throw std::runtime_error("read error");
    std::vector<std::vector<std::int64_t>> channels(C, std::vector<std::int64_t>(frames));
    for (std::size_t i = 0; i < frames; ++i)
      for (unsigned c = 0; c < C; ++c)
        channels[c][i] = all[i * C + c];
    return channels;
  }

  std::vector<std::vector<double>> Reader::readChannels()
  {
    std::size_t const   frames = static_cast<std::size_t>(remaining_);
    unsigned const      C      = format_.channels;
    std::vector<double> all(frames * C);
    if (read(all) != frames)
      throw std::runtime_error("read error");
    std::vector<std::vector<double>> channels(C, std::vector<double>(frames));
    for (std::size_t i = 0; i < frames; ++i)
      for (unsigned c = 0; c < C; ++c)
        channels[c][i] = all[i * C + c];
    return channels;
  }

  // ---------- Writer ----------

  Writer::Writer(std::filesystem::path const &path, FileType type, unsigned channels, std::uint32_t sampleRate,
                 std::uint64_t frames, double gain)
      : type_(type)
      , channels_(channels)
      , frames_(frames)
      , gain_(gain)
  {
    if (channels == 0)
      throw std::invalid_argument("channel count must not be 0");
    if (type.container == Container::Wav && (type.encoding == Encoding::S8 || type.encoding == Encoding::U16 || type.encoding == Encoding::U24 || type.encoding == Encoding::U32))
      throw std::invalid_argument(std::format("WAV cannot hold {} samples (use u8, s16, s24, s32, f32 or f64)", name(type.encoding)));
    if (type.container == Container::Wav && channels > 0xFFFF)
      throw std::invalid_argument("too many channels for WAV");

    file_.reset(std::fopen(path.c_str(), "wb"));
    if (!file_)
      fail(path, "cannot open for writing");
    if (type.container == Container::Wav)
      writeWavHeader(sampleRate);
  }

  void Writer::writeWavHeader(std::uint32_t sampleRate)
  {
    std::uint32_t const bytes     = static_cast<std::uint32_t>(bytesPerSample(type_.encoding));
    bool const          flt       = isFloat(type_.encoding);
    bool const          ext       = channels_ > 2 || (!flt && bytes > 2);
    std::uint16_t const tag       = flt ? kFormatFloat : kFormatPcm;
    std::uint32_t const fmtSize   = ext ? 40 : flt ? 18
                                                   : 16;
    bool const          fact      = flt;
    std::uint64_t const dataBytes = frames_ * channels_ * bytes;
    std::uint64_t const header    = 12 + 8 + fmtSize + (fact ? 12 : 0) + 8;
    std::uint64_t       riffSize  = header - 8 + dataBytes + (dataBytes & 1);
    bool const          rf64      = riffSize > kMax32;
    if (rf64)
      riffSize += 36;

    ByteWriter w;
    w.id(rf64 ? "RF64" : "RIFF");
    w.put<4>(rf64 ? kMax32 : riffSize);
    w.id("WAVE");
    if (rf64)
    {
      w.id("ds64");
      w.put<4>(28);
      w.put<8>(riffSize);
      w.put<8>(dataBytes);
      w.put<8>(frames_);
      w.put<4>(0);  // no table entries
    }
    w.id("fmt ");
    w.put<4>(fmtSize);
    w.put<2>(ext ? kFormatExtensible : tag);
    w.put<2>(channels_);
    w.put<4>(sampleRate);
    w.put<4>(std::uint64_t { sampleRate } * channels_ * bytes);
    w.put<2>(channels_ * bytes);
    w.put<2>(8 * bytes);
    if (fmtSize > 16)
      w.put<2>(fmtSize - 18);  // cbSize
    if (ext)
    {
      w.put<2>(8 * bytes);  // valid bits
      w.put<4>(0);          // channel mask: unspecified
      w.put<2>(tag);
      for (auto b : kGuidTail)
        w.put<1>(b);
    }
    if (fact)
    {
      w.id("fact");
      w.put<4>(4);
      w.put<4>(std::min<std::uint64_t>(frames_, kMax32));
    }
    w.id("data");
    w.put<4>(rf64 ? kMax32 : dataBytes);

    if (std::fwrite(w.bytes.data(), 1, w.bytes.size(), file_.get()) != w.bytes.size())
      throw std::runtime_error("output write error");
  }

  std::size_t Writer::write(std::span<double const> interleaved)
  {
    std::size_t const frames = interleaved.size() / channels_;
    std::size_t const n      = frames * channels_;
    std::size_t const bytes  = bytesPerSample(type_.encoding);
    buffer_.resize(n * bytes);
    clipped_ += encode(type_.encoding, interleaved.data(), buffer_.data(), n, gain_, peak_);
    std::size_t const done = std::fwrite(buffer_.data(), bytes * channels_, frames, file_.get());
    written_ += done;
    return done;
  }

  std::size_t Writer::writeInt(std::span<std::int64_t const> interleaved)
  {
    if (isFloat(type_.encoding))
      throw std::logic_error("integer write to a float file");
    std::size_t const frames = interleaved.size() / channels_;
    std::size_t const n      = frames * channels_;
    std::size_t const bytes  = bytesPerSample(type_.encoding);
    buffer_.resize(n * bytes);
    clipped_ += encodeInt(type_.encoding, interleaved.data(), buffer_.data(), n, peakInt_);
    std::size_t const done = std::fwrite(buffer_.data(), bytes * channels_, frames, file_.get());
    written_ += done;
    return done;
  }

  void Writer::close()
  {
    if (!file_)
      return;
    if (written_ != frames_)
      throw std::logic_error("number of frames written does not match the header");
    std::uint64_t const dataBytes = frames_ * channels_ * bytesPerSample(type_.encoding);
    bool                ok        = true;
    if (type_.container == Container::Wav && (dataBytes & 1))
      ok = std::fputc(0, file_.get()) != EOF;  // chunk padding
    ok = std::fclose(file_.release()) == 0 && ok;
    if (!ok)
      throw std::runtime_error("output write error (disk full?)");
  }
}
