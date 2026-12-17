using ContextVoiceReader.Models;
using NAudio.Wave;

namespace ContextVoiceReader.Services;

public static class WaveFileAnalyzer
{
    public static Task<AudioAnalysisResult> AnalyzeAsync(string path) => Task.Run(() =>
    {
        using var reader = new WaveFileReader(path);
        var format = reader.WaveFormat;
        var bits = format.BitsPerSample;
        if (format.Encoding != WaveFormatEncoding.Pcm || bits != 16)
            throw new NotSupportedException("The initial analyzer supports 16-bit PCM WAV recordings only.");

        var buffer = new byte[64 * 1024];
        long totalSamples = 0, clipped = 0, quiet = 0;
        double peak = 0;
        while (true)
        {
            var read = reader.Read(buffer, 0, buffer.Length);
            if (read <= 0) break;
            var samples = read / 2;
            for (var i = 0; i < samples; i++)
            {
                var value = Math.Abs((int)BitConverter.ToInt16(buffer, i * 2));
                var normalized = value / 32768.0;
                if (normalized > peak) peak = normalized;
                if (value >= 32760) clipped++;
                if (normalized < 0.003) quiet++;
            }
            totalSamples += samples;
        }

        return new AudioAnalysisResult
        {
            Duration = reader.TotalTime,
            SampleRate = format.SampleRate,
            Channels = format.Channels,
            BitsPerSample = bits,
            PeakDbfs = peak <= 0 ? -120 : 20 * Math.Log10(peak),
            ClippedSamplePercent = totalSamples == 0 ? 0 : clipped * 100.0 / totalSamples,
            EstimatedSilencePercent = totalSamples == 0 ? 0 : quiet * 100.0 / totalSamples
        };
    });
}
