from comfy_api.latest import ComfyExtension

from .open_h3.nodes import (
    OpenH3Decode,
    OpenH3DownloadModels,
    OpenH3ExampleVideo,
    OpenH3LoadCheckpoint,
    OpenH3Loader,
    OpenH3Preflight,
    OpenH3PreserveLipSync,
    OpenH3RefineLatent,
    OpenH3Regenerate,
    OpenH3RegenerateIC,
    OpenH3VideoPrompt,
)


class OpenH3Extension(ComfyExtension):
    async def get_node_list(self):
        return [
            OpenH3DownloadModels,
            OpenH3Preflight,
            OpenH3ExampleVideo,
            OpenH3Loader,
            OpenH3Regenerate,
            OpenH3RegenerateIC,
            OpenH3RefineLatent,
            OpenH3LoadCheckpoint,
            OpenH3Decode,
            OpenH3PreserveLipSync,
            OpenH3VideoPrompt,
        ]


async def comfy_entrypoint():
    return OpenH3Extension()
