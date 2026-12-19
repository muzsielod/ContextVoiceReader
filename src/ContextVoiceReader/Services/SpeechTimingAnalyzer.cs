using System.Text.RegularExpressions;
using NAudio.Wave;

namespace ContextVoiceReader.Services;

public sealed record SpeechTimingMetrics(
    double DurationSeconds,
    double ActiveSpeechSeconds,
    double PauseSeconds,
    double LongestPauseSeconds,
    double EstimatedWordsPerMinute);

public sealed class SpeechTimingAnalyzer
{
    private const double WindowSeconds = 0.02;
    private const double WindowsPerSecond = 1.0 / WindowSeconds;

    public Task<SpeechTimingMetrics> AnalyzeAsync(string path, string expectedText) =>
        Task.Run(() => Analyze(path, expectedText));

    private static SpeechTimingMetrics Analyze(string path, string expectedText)
    {
        using var reader = new AudioFileReader(path);
        var channels = Math.Max(1, reader.WaveFormat.Channels);
        var framesPerWindow = Math.Max(1, (int)Math.Round(reader.WaveFormat.SampleRate * WindowSeconds));
        var samplesPerWindow = framesPerWindow * channels;
        var buffer = new float[samplesPerWindow];
        var rmsWindows = new List<double>(Math.Max(1, (int)(reader.TotalTime.TotalSeconds * WindowsPerSecond)));

        long totalSampleFrames = 0;
        while (true)
        {
            var read = reader.Read(buffer, 0, buffer.Length);
            if (read <= 0) break;

            var count = read;
            double sumSquares = 0;
            for (var i = 0; i < count; i++)
            {
                var sample = float.IsFinite(buffer[i]) ? buffer[i] : 0f;
                sumSquares += sample * sample;
            }

            var sampleFrames = Math.Max(1, (int)Math.Ceiling(count / (double)channels));
            totalSampleFrames += sampleFrames;
            rmsWindows.Add(Math.Sqrt(sumSquares / Math.Max(1, count)));
        }

        if (rmsWindows.Count == 0)
            return new SpeechTimingMetrics(reader.TotalTime.TotalSeconds, 0, reader.TotalTime.TotalSeconds,
                reader.TotalTime.TotalSeconds, 0);

        var peakWindowRms = rmsWindows.Max();
        var threshold = Math.Max(0.0025, peakWindowRms * 0.025);
        var activeWindows = 0;
        var longestQuietWindows = 0;
        var currentQuietWindows = 0;
        var quietWindows = 0;

        foreach (var rms in rmsWindows)
        {
            if (rms >= threshold)
            {
                activeWindows++;
                longestQuietWindows = Math.Max(longestQuietWindows, currentQuietWindows);
                currentQuietWindows = 0;
            }
            else
            {
                quietWindows++;
                currentQuietWindows++;
            }
        }
        longestQuietWindows = Math.Max(longestQuietWindows, currentQuietWindows);

        var activeSeconds = activeWindows * WindowSeconds;
        var pauseSeconds = quietWindows * WindowSeconds;
        var longestPauseSeconds = longestQuietWindows * WindowSeconds;
        var duration = reader.TotalTime.TotalSeconds;
        var wordCount = Regex.Matches(expectedText ?? "", @"[\p{L}\p{N}]+").Count;
        var wpm = activeSeconds > 0 ? wordCount / activeSeconds * 60.0 : 0;

        return new SpeechTimingMetrics(
            duration,
            activeSeconds,
            Math.Max(0, duration - activeSeconds),
            longestPauseSeconds,
            wpm);
    }
}
