using NAudio.Wave;

namespace ContextVoiceReader.Services;

public sealed class RecordingStoppedEventArgs(Exception? error) : EventArgs
{
    public Exception? Error { get; } = error;
}

public sealed class AudioRecordingService : IDisposable
{
    private WaveInEvent? _input;
    private WaveFileWriter? _writer;
    private TaskCompletionSource? _stopCompletion;
    private Exception? _recordingError;
    public bool IsRecording { get; private set; }
    public event EventHandler<double>? LevelChanged;
    public event EventHandler<RecordingStoppedEventArgs>? RecordingStopped;

    public Task StartAsync(string path)
    {
        if (IsRecording) throw new InvalidOperationException("A recording is already active.");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        _recordingError = null;
        _stopCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _input = new WaveInEvent
        {
            DeviceNumber = -1,
            WaveFormat = new WaveFormat(48000, 16, 1),
            BufferMilliseconds = 100
        };
        _writer = new WaveFileWriter(path, _input.WaveFormat);
        _input.DataAvailable += OnDataAvailable;
        _input.RecordingStopped += OnStopped;
        _input.StartRecording();
        IsRecording = true;
        return Task.CompletedTask;
    }

    private void OnDataAvailable(object? sender, WaveInEventArgs e)
    {
        try
        {
            _writer?.Write(e.Buffer, 0, e.BytesRecorded);
            long sum = 0;
            short peak = 0;
            var count = e.BytesRecorded / 2;
            for (var i = 0; i < count; i++)
            {
                var sample = Math.Abs((int)BitConverter.ToInt16(e.Buffer, i * 2));
                sum += (long)sample * sample;
                if (sample > peak) peak = (short)Math.Min(sample, short.MaxValue);
            }
            var rms = count == 0 ? 0 : Math.Sqrt((double)sum / count) / short.MaxValue;
            LevelChanged?.Invoke(this, rms);
        }
        catch (Exception ex) { _recordingError = ex; }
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
        try { _writer?.Dispose(); } catch (Exception ex) { _recordingError ??= ex; }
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
