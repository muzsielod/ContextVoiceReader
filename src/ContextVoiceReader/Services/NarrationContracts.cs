namespace ContextVoiceReader.Services;

public enum DeliveryStyle { Neutral, Calm, Storytelling, Suspense, Mystery, Sadness, Excitement, Dialogue }

public sealed record NarrationSegment(
    int ParagraphIndex,
    string Text,
    DeliveryStyle Style,
    double Intensity,
    double Pace,
    TimeSpan PauseBefore,
    TimeSpan PauseAfter,
    string? CharacterLabel = null);

public sealed record NarrationPlan(
    string Language,
    IReadOnlyList<NarrationSegment> Segments,
    string ContextSummary);

/// <summary>Analyzes several neighboring paragraphs together, preserving narrative continuity.</summary>
public interface INarrationDirector
{
    Task<NarrationPlan> CreatePlanAsync(DocumentText document, CancellationToken cancellationToken = default);
}

/// <summary>Provider boundary: implementations may be local or explicitly approved hosted services.</summary>
public interface IVoiceSynthesisProvider
{
    string ProviderId { get; }
    IReadOnlySet<string> SupportedLanguages { get; }
    Task SynthesisAsync(NarrationPlan plan, string outputPath, CancellationToken cancellationToken = default);
}
