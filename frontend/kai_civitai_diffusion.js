import { registerCivitaiPanel } from "./kai_civitai_common.js";

// Civitai info panel for the diffusion model loader node (files in models/unet,
// models/diffusion_models). Checkpoints usually have no trigger words: the
// triggers block is hidden automatically when the cache has none.
registerCivitaiPanel({
    extensionName: "ComfyUI.KaiCivitaiDiffusion",
    nodeName: "KaiCivitaiDiffusionModelLoader",
    widgetName: "unet_name",
    fetchUrl: "/kai/civitai/diffusion/fetch",
    clearUrl: "/kai/civitai/diffusion/clear",
    orphansUrl: "/kai/clear-orphans",
    peekUrl: "/kai/civitai/diffusion/peek",
    hashStatusUrl: "/kai/civitai/diffusion/hash-status",
    classesUrl: "/kai/civitai/diffusion/classes",
    fetchBodyKey: "unet_name",
});
