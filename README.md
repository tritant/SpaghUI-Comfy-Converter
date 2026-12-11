# SpaghUI Comfy Converter

Use ComfyUI custom-node packs in [SpaghUI](https://github.com/orion4d/SpaghUI).

The converter turns a ComfyUI pack (ZIP or GitHub link) into a native SpaghUI pack and installs it. The pack's own code and interface are kept as they are. You don't need to install ComfyUI.

## Install

Install it from the SpaghUI Manager. You can also copy this folder into `SpaghUI/data/custom_nodes/spaghui_comfy_converter`.

Restart SpaghUI.

## Use

1. Add the **ComfyUI Pack Converter** node (Utilities).
2. Click **Convert ZIP…** and choose a pack's ZIP, or paste its GitHub link and click **Convert GitHub**.
3. Restart SpaghUI.

The pack's nodes now show in the node list. To update a pack, convert it again with **Replace an existing converted pack** ticked.

## What works

- Most image, mask, text, math and utility nodes
- Most pack interfaces (custom widgets, menus, previews)
- Model nodes, for model types that SpaghUI supports

Tested with rgthree-comfy, ComfyUI-KJNodes, ComfyUI_essentials and WAS Node Suite.

## Limits

- Some model nodes modify ComfyUI's internals. They can't work in SpaghUI.
- Some interface-only nodes don't exist in SpaghUI yet, such as group bypassers and bookmarks.
- A converted pack runs with SpaghUI's permissions. Only convert packs you trust.

## License

MIT
