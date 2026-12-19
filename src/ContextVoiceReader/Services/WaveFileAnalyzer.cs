using ContextVoiceReader.Models;
using NAudio.Wave;

namespace ContextVoiceReader.Services;

public static class WaveFileAnalyzer
{
    public static Task<AudioAnalysisResult> AnalyzeAsync(string path) => Task.Run(() =>
    {
        using var reader = new WaveFileReader(path);
        var format = reader.WaveFormat;
        var isFloat = format.Encoding == WaveFormatEncoding.IeeeFloat;
        if ((!isFloat && format.Encoding != WaveFormatEncoding.Pcm) ||
            (format.BitsPerSample != 16 && format.BitsPerSample != 24 && format.BitsPerSample != 32))
            throw new NotSupportedException("Supported input is PCM WAV at 16/24/32-bit or 32-bit IEEE float.");

        var bytesPerSample = format.BitsPerSample / 8;
        var bufferSize = 64 * 1024;
        bufferSize -= bufferSize % Math.Max(1, format.BlockAlign);
        var buffer = new byte[bufferSize];
        long totalSamples = 0, clipped = 0, quiet = 0;
        double peak = 0, sum = 0, sumSquares = 0;

        while (true)
        {
            var read = reader.Read(buffer, 0, buffer.Length);
            if (read <= 0) break;
            var samples = read / bytesPerSample;

            for (var i = 0; i < samples; i++)
            {
                var offset = i * bytesPerSample;
                double normalized;
                bool isClipped;

                if (isFloat)
                {
                    normalized = BitConverter.ToSingle(buffer, offset);
                    isClipped = Math.Abs(normalized) >= 0.9999;
                }
                else if (format.BitsPerSample == 16)
                {
                    var value = BitConverter.ToInt16(buffer, offset);
                    normalized = value / 32768.0;
                    isClipped = Math.Abs((int)value) >= 32760;
                }
                else if (format.BitsPerSample == 24)
                {
                    var value = buffer[offset] | (buffer[offset + 1] << 8) | (buffer[offset + 2] << 16);
                    if ((value & 0x800000) != 0) value |= unchecked((int)0xFF000000);
                    normalized = value / 8388608.0;
                    isClipped = Math.Abs((long)value) >= 8380000;
                }
                else
                {
                    var value = BitConverter.ToInt32(buffer, offset);
                    normalized = value / 2147483648.0;
                    isClipped = Math.Abs((long)value) >= 2147000000;
                }

                if (!double.IsFinite(normalized)) normalized = 0;
                var magnitude = Math.Abs(normalized);
                if (magnitude > peak) peak = magnitude;
                sum += normalized;
                sumSquares += normalized * normalized;
                if (isClipped) clipped++;
                if (magnitude < 0.003) quiet++;
            }

            totalSamples += samples;
        }

        return new AudioAnalysisResult
        {
            Duration = reader.TotalTime,
            SampleRate = format.SampleRate,
            Channels = format.Channels,
            BitsPerSample = format.BitsPerSample,
            PeakDbfs = peak <= 0 ? -120 : 20 * Math.Log10(peak),
            RmsDbfs = totalSamples == 0 || sumSquares <= 0
                ? -120
                : 20 * Math.Log10(Math.Sqrt(sumSquares / totalSamples)),
            DcOffset = totalSamples == 0 ? 0 : sum / totalSamples,
            ClippedSamplePercent = totalSamples == 0 ? 0 : clipped * 100.0 / totalSamples,
            EstimatedSilencePercent = totalSamples == 0 ? 0 : quiet * 100.0 / totalSamples
        };
    });
}
