import av
from pathlib import Path

file_path = Path("data/uploads/overfitting_vs_underfitting_sample.mp4")

print("=" * 60)
print("VIDEO FILE INSPECTION")
print("=" * 60)

print(f"File exists: {file_path.is_file()}")
print(f"File size: {file_path.stat().st_size / (1024 ** 2):.2f} MB")
print(f"PyAV version: {av.__version__}")

with av.open(str(file_path)) as container:

    print(f"\nContainer format: {container.format.name}")

    print(f"Total streams: {len(container.streams)}")
    print(f"Video streams: {len(container.streams.video)}")
    print(f"Audio streams: {len(container.streams.audio)}")

    print("\nSTREAM DETAILS")
    print("-" * 60)

    for stream in container.streams:

        print(f"\nStream index: {stream.index}")
        print(f"Stream type: {stream.type}")
        print(f"Codec: {stream.codec_context.name}")

    if len(container.streams.audio) == 0:

        print("\nERROR: No audio stream found.")

    else:

        print("\nAudio stream detected successfully.")