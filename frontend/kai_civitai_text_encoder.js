import { registerCivitaiPanel } from "./kai_civitai_common.js";

// Civitai info panel for the text encoder loader node (files in
// models/text_encoders, models/clip). Text encoders usually have no trigger
// words: the triggers block is hidden automatically when the cache has none.
registerCivitaiPanel({
    extensionName: "ComfyUI.KaiCivitaiTextEncoder",
    nodeName: "KaiCivitaiTextEncoderLoader",
    widgetName: "clip_name",
    fetchUrl: "/kai/civitai/text_encoder/fetch",
    clearUrl: "/kai/civitai/text_encoder/clear",
    orphansUrl: "/kai/clear-orphans",
    peekUrl: "/kai/civitai/text_encoder/peek",
    hashStatusUrl: "/kai/civitai/text_encoder/hash-status",
    classesUrl: "/kai/civitai/text_encoder/classes",
    fetchBodyKey: "clip_name",
});
