using System.IO;
using ContextVoiceReader.Models;
using System.ComponentModel;
using System.Runtime.CompilerServices;

namespace ContextVoiceReader;

public sealed class BatchRecordingItem : INotifyPropertyChanged
{
    private bool _isSelected;

    public BatchRecordingItem(RecordingEntry entry, string promptText, string recordingPath)
    {
        Entry = entry;
        PromptText = promptText;
        RecordingPath = recordingPath;
        FileName = Path.GetFileName(recordingPath);
    }

    public RecordingEntry Entry { get; }
    public string PromptText { get; }
    public string RecordingPath { get; }
    public string FileName { get; }

    public bool IsSelected
    {
        get => _isSelected;
        set
        {
            if (_isSelected == value) return;
            _isSelected = value;
            OnPropertyChanged();
        }
    }

    public event PropertyChangedEventHandler? PropertyChanged;
    private void OnPropertyChanged([CallerMemberName] string? propertyName = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
}
