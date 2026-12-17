import { registerCivitaiPanel } from "./kai_civitai_common.js";

// Civitai info panel for the LoRA loader node (files in models/loras).
registerCivitaiPanel({
    extensionName: "ComfyUI.KaiCivitaiLoRA",
    nodeName: "KaiCivitaiLoRALoader",
    widgetName: "lora_name",
    fetchUrl: "/kai/civitai/fetch",
    clearUrl: "/kai/civitai/clear",
    orphansUrl: "/kai/clear-orphans",
    peekUrl: "/kai/civitai/peek",
    hashStatusUrl: "/kai/civitai/hash-status",
    classesUrl: "/kai/civitai/classes",
    fetchBodyKey: "lora_name",
});
