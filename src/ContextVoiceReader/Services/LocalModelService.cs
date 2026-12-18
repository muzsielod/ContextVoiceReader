using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;

namespace ContextVoiceReader.Services;

public sealed class LocalModelService
{
    private readonly string _localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);

    public string RuntimeRoot => Path.Combine(_localAppData, "ContextVoiceReader", "ModelRuntime", "MOSS-TTS-Nano");
    public string SourceDirectory => Path.Combine(RuntimeRoot, "source");
    public string PythonExecutable => Path.Combine(RuntimeRoot, "venv", "Scripts", "python.exe");
    public string InferenceScript => Path.Combine(SourceDirectory, "infer_onnx.py");
    public string OutputDirectory => Path.Combine(_localAppData, "ContextVoiceReader", "VoiceData", "Generated");
    public string SmokeTestAudio => Path.Combine(RuntimeRoot, "moss-model-install-test.wav");

    public bool IsPrepared =>
        File.Exists(PythonExecutable) &&
        File.Exists(InferenceScript) &&
        File.Exists(Path.Combine(SourceDirectory, "models", "MOSS-TTS-Nano-100M-ONNX", "browser_poc_manifest.json")) &&
        File.Exists(Path.Combine(SourceDirectory, "models", "MOSS-Audio-Tokenizer-Nano-ONNX", "codec_browser_onnx_meta.json")) &&
        File.Exists(SmokeTestAudio) &&
        new FileInfo(SmokeTestAudio).Length > 44;

    public string GetStatusText() => IsPrepared
        ? "Ready locally. ONNX Runtime CPU model files are installed."
        : "Not prepared. The first setup downloads the public model files; your recordings are not uploaded.";

    public async Task PrepareAsync(Action<string>? reportLine = null)
    {
        var setupScript = Path.Combine(AppContext.BaseDirectory, "tools", "Setup-MossTtsNano.ps1");
        if (!File.Exists(setupScript))
        {
            throw new FileNotFoundException(
                "The local model setup script was not found beside the application.",
                setupScript);
        }

        Directory.CreateDirectory(RuntimeRoot);

        var startInfo = CreateBaseStartInfo("powershell.exe");
        startInfo.WorkingDirectory = AppContext.BaseDirectory;
        startInfo.ArgumentList.Add("-NoProfile");
        startInfo.ArgumentList.Add("-ExecutionPolicy");
        startInfo.ArgumentList.Add("Bypass");
        startInfo.ArgumentList.Add("-File");
        startInfo.ArgumentList.Add(setupScript);
        startInfo.ArgumentList.Add("-InstallRoot");
        startInfo.ArgumentList.Add(RuntimeRoot);

        var result = await RunProcessAsync(startInfo, reportLine);
        if (result.ExitCode != 0)
        {
            throw new InvalidOperationException(
                "Local model setup failed. " + FormatProcessErrors(result.Errors));
        }

        if (!IsPrepared)
        {
            throw new InvalidOperationException(
                "The setup script finished, but the expected Python runtime or ONNX model files are missing.");
        }
    }

    public async Task<string> GenerateAsync(
        string text,
        string referenceAudioPath,
        string languageCode,
        Action<string>? reportLine = null,
        string? requestedOutputPath = null)
    {
        if (!IsPrepared)
        {
            throw new InvalidOperationException("Prepare the local model before generating speech.");
        }

        if (string.IsNullOrWhiteSpace(text))
        {
            throw new ArgumentException("Enter some text to synthesize.", nameof(text));
        }

        if (languageCode is not ("en" or "hu"))
        {
            throw new ArgumentException("The selected language must be English or Hungarian.", nameof(languageCode));
        }

        if (string.IsNullOrWhiteSpace(referenceAudioPath) || !File.Exists(referenceAudioPath))
        {
            throw new FileNotFoundException("Choose an existing local WAV reference recording.", referenceAudioPath);
        }

        if (!string.Equals(Path.GetExtension(referenceAudioPath), ".wav", StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("The first model test accepts WAV reference recordings only.", nameof(referenceAudioPath));
        }

        Directory.CreateDirectory(OutputDirectory);
        var outputPath = string.IsNullOrWhiteSpace(requestedOutputPath)
            ? Path.Combine(OutputDirectory, $"MOSS-{languageCode}-{DateTime.Now:yyyyMMdd-HHmmss-fff}.wav")
            : Path.GetFullPath(requestedOutputPath);
        Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);
        if (File.Exists(outputPath))
            throw new IOException($"Refusing to overwrite an existing generated file: {outputPath}");

        var startInfo = CreateBaseStartInfo(PythonExecutable);
        startInfo.WorkingDirectory = SourceDirectory;
        startInfo.ArgumentList.Add(InferenceScript);
        startInfo.ArgumentList.Add("--text");
        startInfo.ArgumentList.Add(text);
        startInfo.ArgumentList.Add("--prompt-audio-path");
        startInfo.ArgumentList.Add(Path.GetFullPath(referenceAudioPath));
        startInfo.ArgumentList.Add("--output-audio-path");
        startInfo.ArgumentList.Add(outputPath);
        startInfo.ArgumentList.Add("--cpu-threads");
        startInfo.ArgumentList.Add("4");
        startInfo.ArgumentList.Add("--realtime-streaming-decode");
        startInfo.ArgumentList.Add("1");
        startInfo.ArgumentList.Add("--disable-wetext-processing");
        startInfo.ArgumentList.Add("--disable-normalize-tts-text");

        // Generation is deliberately offline. The model weights must already have been
        // downloaded by PrepareAsync; this process cannot contact a model host.
        startInfo.Environment["HF_HUB_OFFLINE"] = "1";

        reportLine?.Invoke($"Generating {languageCode.ToUpperInvariant()} speech with local CPU inference…");
        var result = await RunProcessAsync(startInfo, reportLine);
        if (result.ExitCode != 0)
        {
            throw new InvalidOperationException(
                "Local speech generation failed. " + FormatProcessErrors(result.Errors));
        }

        if (!File.Exists(outputPath) || new FileInfo(outputPath).Length == 0)
        {
            throw new InvalidOperationException("The model process ended without producing a WAV file.");
        }

        return outputPath;
    }

    private static ProcessStartInfo CreateBaseStartInfo(string executable)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = executable,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };

        startInfo.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
        startInfo.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
        startInfo.Environment["TOKENIZERS_PARALLELISM"] = "false";
        return startInfo;
    }

    private static async Task<(int ExitCode, List<string> Errors)> RunProcessAsync(
        ProcessStartInfo startInfo,
        Action<string>? reportLine)
    {
        using var process = new Process { StartInfo = startInfo };
        var errors = new ConcurrentQueue<string>();

        if (!process.Start())
        {
            throw new InvalidOperationException($"Could not start process: {startInfo.FileName}");
        }

        var stdoutTask = PumpLinesAsync(process.StandardOutput, reportLine, null);
        var stderrTask = PumpLinesAsync(process.StandardError, reportLine, errors);

        await process.WaitForExitAsync();
        await Task.WhenAll(stdoutTask, stderrTask);

        return (process.ExitCode, errors.ToList());
    }

    private static async Task PumpLinesAsync(
        StreamReader reader,
        Action<string>? reportLine,
        ConcurrentQueue<string>? errors)
    {
        while (await reader.ReadLineAsync() is { } line)
        {
            if (errors is not null && !string.IsNullOrWhiteSpace(line))
            {
                errors.Enqueue(line);
            }

            reportLine?.Invoke(line);
        }
    }

    private static string FormatProcessErrors(IReadOnlyList<string> errors)
    {
        if (errors.Count == 0)
        {
            return "See the model setup log in the application for details.";
        }

        var usefulLines = errors.TakeLast(12);
        return string.Join(Environment.NewLine, usefulLines);
    }
}
