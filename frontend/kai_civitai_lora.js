import { registerCivitaiPanel } from "./kai_civitai_common.js";

// Civitai info panel for the LoRA loader node (files in models/loras).
registerCivitaiPanel({
    extensionName: "ComfyUI.KaiCivitaiLoRA",
    nodeName: "KaiCivitaiLoRALoader",
    widgetName: "lora_name",
    fetchUrl: "/kai/civitai/fetch",
    peekUrl: "/kai/civitai/peek",
    hashStatusUrl: "/kai/civitai/hash-status",
    fetchBodyKey: "lora_name",
});
