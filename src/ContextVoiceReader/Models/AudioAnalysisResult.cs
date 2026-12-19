namespace ContextVoiceReader.Models;

public sealed class AudioAnalysisResult
{
    public TimeSpan Duration { get; init; }
    public int SampleRate { get; init; }
    public int Channels { get; init; }
    public int BitsPerSample { get; init; }
    public double PeakDbfs { get; init; }
    public double RmsDbfs { get; init; }
    public double DcOffset { get; init; }
    public double ClippedSamplePercent { get; init; }
    public double EstimatedSilencePercent { get; init; }
}
