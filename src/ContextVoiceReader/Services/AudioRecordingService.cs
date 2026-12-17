using System.IO;
using NAudio.Wave;

namespace ContextVoiceReader.Services;

public sealed class RecordingStoppedEventArgs(Exception? error) : EventArgs
{
    public Exception? Error { get; } = error;
}

public sealed class RecordingLevelEventArgs(double rms) : EventArgs
{
    public double Rms { get; } = rms;
}

public sealed class AudioRecordingService : IDisposable
{
    private WaveInEvent? _input;
    private WaveFileWriter? _writer;
    private TaskCompletionSource? _stopCompletion;
    private Exception? _recordingError;

    public bool IsRecording { get; private set; }
    public event EventHandler<RecordingLevelEventArgs>? LevelChanged;
    public event EventHandler<RecordingStoppedEventArgs>? RecordingStopped;

    public Task StartAsync(string path)
    {
        if (IsRecording) throw new InvalidOperationException("A recording is already active.");
        var directory = Path.GetDirectoryName(path);
        if (string.IsNullOrWhiteSpace(directory)) throw new ArgumentException("A valid output directory is required.", nameof(path));
        Directory.CreateDirectory(directory);

        _recordingError = null;
        _stopCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _input = new WaveInEvent
        {
            DeviceNumber = 0,
            WaveFormat = new WaveFormat(48000, 16, 1),
            BufferMilliseconds = 100
        };

        try
        {
            _writer = new WaveFileWriter(path, _input.WaveFormat);
            _input.DataAvailable += OnDataAvailable;
            _input.RecordingStopped += OnStopped;
            _input.StartRecording();
            IsRecording = true;
        }
        catch
        {
            _writer?.Dispose();
            _writer = null;
            _input.Dispose();
            _input = null;
            throw;
        }

        return Task.CompletedTask;
    }

    private void OnDataAvailable(object? sender, WaveInEventArgs e)
    {
        try
        {
            _writer?.Write(e.Buffer, 0, e.BytesRecorded);
            var count = e.BytesRecorded / 2;
            if (count == 0) return;

            double sumSquares = 0;
            for (var i = 0; i < count; i++)
            {
                var sample = BitConverter.ToInt16(e.Buffer, i * 2) / 32768.0;
                sumSquares += sample * sample;
            }

            var rms = Math.Sqrt(sumSquares / count);
            LevelChanged?.Invoke(this, new RecordingLevelEventArgs(rms));
        }
        catch (Exception ex)
        {
            _recordingError ??= ex;
        }
    }

    public async Task StopAsync()
    {
        if (!IsRecording) return;
        IsRecording = false;
        _input?.StopRecording();
        if (_stopCompletion is not null) await _stopCompletion.Task;
    }

    private void OnStopped(object? sender, StoppedEventArgs e)
    {
        _recordingError ??= e.Exception;
        try { _writer?.Dispose(); }
        catch (Exception ex) { _recordingError ??= ex; }
        _writer = null;

        _input?.Dispose();
        _input = null;
        _stopCompletion?.TrySetResult();
        RecordingStopped?.Invoke(this, new RecordingStoppedEventArgs(_recordingError));
    }

    public void Dispose()
    {
        if (IsRecording) StopAsync().GetAwaiter().GetResult();
        _writer?.Dispose();
        _input?.Dispose();
    }
}
