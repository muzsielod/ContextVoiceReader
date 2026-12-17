namespace ContextVoiceReader.Services;

/// <summary>Normalized document text with stable paragraph boundaries for context-aware narration.</summary>
public sealed record DocumentText(string Title, string Language, IReadOnlyList<DocumentParagraph> Paragraphs);

public sealed record DocumentParagraph(int Index, string Text, string? Chapter = null);

public interface IDocumentImporter
{
    bool CanImport(string filePath);
    Task<DocumentText> ImportAsync(string filePath, CancellationToken cancellationToken = default);
}
