import { app } from "../../scripts/app.js";

// Shared Civitai panel for the Kai loader nodes. Each entry file
// (kai_civitai_lora.js / kai_civitai_diffusion.js) calls registerCivitaiPanel()
// with its own extension name, node name, widget name and fetch endpoint.
const API_BASE = "/kai/civitai";
const PREVIEW_HEIGHT = 200;
const MAX_IMAGE_CACHE = 50;
const _imageCacheKeys = [];
const _imageCache = {};

export function registerCivitaiPanel(opts) {

    app.registerExtension({

        name: opts.extensionName,

    async setup() {
        const style = document.createElement("style");
        style.textContent = `
            .comfy-node input[type="button"] {
                transition: filter 0.15s ease;
            }
            .comfy-node input[type="button"]:hover {
                filter: brightness(1.3);
                cursor: pointer;
            }
        `;
        document.head.appendChild(style);
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== opts.nodeName) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function() {
            onNodeCreated?.apply(this, arguments);
            addCivitaiWidgets(this, opts);
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function(o) {
            onConfigure?.apply(this, arguments);
            this.civitai_cache = o.civitai_cache || null;
            this.civitai_image_index = o.civitai_image_index || 0;
            this.civitai_json_expanded = o.civitai_json_expanded || false;
            this.civitai_nsfw_unblurred = {};
            updateButtonLabel(this);
            if (this.civitai_domWidget) updatePreviewContent(this);
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function() {
            if (this.civitai_abortController) this.civitai_abortController.abort();
            if (this.civitai_cache?.hash) {
                const h = this.civitai_cache.hash;
                for (let i = _imageCacheKeys.length - 1; i >= 0; i--) {
                    if (_imageCacheKeys[i].startsWith(h + "_")) {
                        delete _imageCache[_imageCacheKeys.splice(i, 1)[0]];
                    }
                }
            }
            return onRemoved?.apply(this, arguments);
        };
    },
    });
}

function addCivitaiWidgets(node, opts) {
    node.civitai_cache = null;
    node.civitai_image_index = 0;
    node.civitai_loading = false;
    node.civitai_nsfw_unblurred = {};
    node.civitai_json_expanded = false;

    // Fetch / Refresh button
    node.civitai_button = node.addWidget("button", "fetch", "Fetch Civitai Info", () => {
        doFetch(node, node.civitai_cache !== null, opts);
    }, { serialize: false });

    // Button hover highlight
    const btnEl = node.civitai_button?.inputEl || node.civitai_button?.element;
    if (btnEl) {
        btnEl.style.transition = "filter 0.15s ease";
        btnEl.addEventListener("mouseenter", () => { btnEl.style.filter = "brightness(1.3)"; btnEl.style.cursor = "pointer"; });
        btnEl.addEventListener("mouseleave", () => { btnEl.style.filter = "brightness(1.0)"; });
    }

    // Model file dropdown change → reset cache
    const modelWidget = node.widgets.find(w => w.name === opts.widgetName);
    if (modelWidget) {
        const orig = modelWidget.callback;
        modelWidget.callback = function(v) {
            orig?.apply(this, arguments);
            if (node.civitai_lastModel !== v) {
                node.civitai_lastModel = v;
                node.civitai_cache = null;
                node.civitai_image_index = 0;
                node.civitai_nsfw_unblurred = {};
                updateButtonLabel(node);
                updatePreviewContent(node);
            }
        };
    }

    // DOM widget for triggers + preview (uses addDOMWidget – works in V1 + Vue V2)
    const domContainer = document.createElement("div");
    domContainer.style.cssText = "margin:4px 0;";

    // Base generation model line (Civitai "baseModel", e.g. SDXL 1.0, Pony, Flux.1 D) — first line, above triggers
    const modelEl = document.createElement("div");
    modelEl.style.cssText =
        "display:none;color:#aaa;font:11px sans-serif;padding:2px 2px;word-break:break-word;";
    domContainer.appendChild(modelEl);

    // Triggers header row: label on the left, Copy button on the top right
    const triggersHeader = document.createElement("div");
    triggersHeader.style.cssText =
        "display:none;align-items:center;justify-content:space-between;margin:2px 0 0 0;";

    const triggersLabel = document.createElement("div");
    triggersLabel.style.cssText = "color:#888;font:11px sans-serif;padding:2px 2px;";
    triggersLabel.textContent = "Triggers:";
    triggersHeader.appendChild(triggersLabel);

    const copyAllBtn = document.createElement("input");
    copyAllBtn.type = "button";
    copyAllBtn.value = "Copy";
    copyAllBtn.title = "Copy all trigger words";
    copyAllBtn.style.cssText =
        "background:#2a2a2a;color:#ccc;border:1px solid #444;border-radius:3px;" +
        "font:11px sans-serif;padding:1px 8px;";
    copyAllBtn.addEventListener("click", () => {
        flash(copyAllBtn);
        const words = node.civitai_cache?.triggerWords || [];
        copyText(words.join(", "));
    });
    triggersHeader.appendChild(copyAllBtn);

    domContainer.appendChild(triggersHeader);

    // Trigger words as a comma-separated list of clickable blocks (click a word to copy it)
    const triggersEl = document.createElement("div");
    triggersEl.style.cssText =
        "margin:2px 0;max-height:52px;overflow-y:auto;font:12px sans-serif;color:#aaa;line-height:22px;";
    domContainer.appendChild(triggersEl);

    // Description (Markdown) preview inside a scrollable max-height container
    const descLabel = document.createElement("div");
    descLabel.style.cssText =
        "color:#888;font:11px sans-serif;padding:2px 2px;display:none;";
    descLabel.textContent = "Description:";
    domContainer.appendChild(descLabel);

    const descEl = document.createElement("div");
    descEl.style.cssText =
        "display:none;background:#1a1a1a;color:#bbb;font:12px sans-serif;margin:2px 0;" +
        "padding:6px;max-height:200px;overflow-y:auto;overflow-x:hidden;word-break:break-word;border-radius:3px;";
    domContainer.appendChild(descEl);

    // JSON preview text block — collapsed by default, click the label to expand
    const jsonLabel = document.createElement("div");
    jsonLabel.style.cssText =
        "color:#888;font:11px sans-serif;padding:2px 2px;display:none;cursor:pointer;user-select:none;";
    jsonLabel.textContent = "JSON:";
    jsonLabel.addEventListener("click", () => {
        node.civitai_json_expanded = !node.civitai_json_expanded;
        flash(jsonLabel);
        updatePreviewContent(node);
    });
    domContainer.appendChild(jsonLabel);

    const jsonEl = document.createElement("pre");
    jsonEl.style.cssText =
        "background:#1a1a1a;color:#9cdcfe;font:11px monospace;margin:2px 0;" +
        "padding:4px 6px;max-height:160px;overflow-y:auto;border-radius:3px;" +
        "white-space:pre-wrap;word-break:break-word;display:none;";
    domContainer.appendChild(jsonEl);

    // Wheel over a scrollable text block scrolls it natively instead of zooming the canvas.
    // data-capture-wheel + focus is the mechanism native ComfyUI text widgets use:
    // once the block holds document.activeElement, the app does not forward the wheel to the canvas.
    for (const el of [triggersEl, descEl, jsonEl]) {
        el.setAttribute("data-capture-wheel", "true");
        el.tabIndex = -1;
        el.style.outline = "none";
        el.addEventListener("pointerdown", (e) => { e.stopPropagation(); el.focus(); });
        el.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
    }

    // Preview area
    const preview = document.createElement("div");
    preview.style.cssText =
        "background:#1a1a1a;border-radius:4px;margin:4px 0;" +
        `height:${PREVIEW_HEIGHT}px;position:relative;overflow:hidden;` +
        "display:none;align-items:center;justify-content:center;";

    const img = document.createElement("img");
    img.style.cssText = "max-width:100%;max-height:100%;object-fit:contain;";
    preview.appendChild(img);

    const video = document.createElement("video");
    video.controls = true;
    video.preload = "metadata";
    // min-width keeps the full native control bar visible (narrow videos collapse into the ⋮ menu)
    video.style.cssText = "min-width:300px;max-width:100%;max-height:100%;object-fit:contain;display:none;background:#000;";
    preview.appendChild(video);

    const nsfw = document.createElement("div");
    nsfw.style.cssText =
        "display:none;position:absolute;inset:0;background:rgba(0,0,0,0.35);" +
        "align-items:center;justify-content:center;";
    nsfw.innerHTML = '<span style="background:rgba(255,0,0,0.8);color:#fff;padding:4px 12px;border-radius:3px;font:bold 14px sans-serif;">NSFW</span>';
    preview.appendChild(nsfw);

    const pagination = document.createElement("div");
    pagination.style.cssText =
        "position:absolute;bottom:0;left:0;right:0;background:rgba(0,0,0,0.5);" +
        "color:#fff;font:12px sans-serif;text-align:center;padding:2px 0;";
    preview.appendChild(pagination);

    const arrowL = document.createElement("div");
    arrowL.style.cssText =
        "position:absolute;left:0;top:0;bottom:0;width:30px;display:none;" +
        "align-items:center;justify-content:center;color:#fff;font-size:18px;" +
        "cursor:pointer;background:rgba(0,0,0,0.2);";
    arrowL.textContent = "◀";
    preview.appendChild(arrowL);

    const arrowR = document.createElement("div");
    arrowR.style.cssText =
        "position:absolute;right:0;top:0;bottom:0;width:30px;display:none;" +
        "align-items:center;justify-content:center;color:#fff;font-size:18px;" +
        "cursor:pointer;background:rgba(0,0,0,0.2);";
    arrowR.textContent = "▶";
    preview.appendChild(arrowR);

    domContainer.appendChild(preview);

    // Pointer handler for pagination + NSFW reveal + copy image to clipboard.
    // pointerdown (not click): the app layer can swallow click on DOM widgets, pointerdown always reaches us.
    preview.title = "Click the image to copy it (paste elsewhere as an image)";
    preview.addEventListener("pointerdown", (e) => {
        const c = node.civitai_cache;
        if (!c) return;
        const imgs = c.images || [];
        if (!imgs.length) return;
        const rect = preview.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const i = node.civitai_image_index || 0;
        if (imgs.length > 1 && mx < 30) {
            node.civitai_image_index = (i - 1 + imgs.length) % imgs.length;
            updatePreviewContent(node);
        } else if (imgs.length > 1 && mx > rect.width - 30) {
            node.civitai_image_index = (i + 1) % imgs.length;
            updatePreviewContent(node);
        } else if (imgs[i]?.nsfw && !node.civitai_nsfw_unblurred[i]) {
            node.civitai_nsfw_unblurred[i] = true;
            updatePreviewContent(node);
        } else {
            copyPreviewImage(node);
        }
    });

    // Store refs
    node.civitai_modelEl = modelEl;
    node.civitai_triggersHeaderEl = triggersHeader;
    node.civitai_copyAllBtnEl = copyAllBtn;
    node.civitai_triggersEl = triggersEl;
    node.civitai_descLabelEl = descLabel;
    node.civitai_descEl = descEl;
    node.civitai_jsonLabelEl = jsonLabel;
    node.civitai_jsonEl = jsonEl;
    node.civitai_previewEl = preview;
    node.civitai_previewImg = img;
    node.civitai_previewVideo = video;
    node.civitai_previewNsfw = nsfw;
    node.civitai_previewPagination = pagination;
    node.civitai_previewArrowL = arrowL;
    node.civitai_previewArrowR = arrowR;

    // Register as DOM widget – the frontend places it automatically
    node.civitai_domWidget = node.addDOMWidget("civitai_info", "custom", domContainer, {
        getMinHeight() { return PREVIEW_HEIGHT + 30; },
        serialize: false,
    });

    // Populate with cached data restored from workflow (onConfigure fires before onNodeCreated)
    updatePreviewContent(node);

    node.setSize(node.computeSize());
}

async function doFetch(node, force, opts) {
    if (node.civitai_loading) return;
    const modelWidget = node.widgets.find(w => w.name === opts.widgetName);
    if (!modelWidget?.value) return;

    if (node.civitai_abortController) node.civitai_abortController.abort();
    node.civitai_abortController = new AbortController();

    node.civitai_loading = true;
    updateButtonLabel(node, "Loading...");

    try {
        const resp = await fetch(opts.fetchUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ [opts.fetchBodyKey]: modelWidget.value, force }),
            signal: node.civitai_abortController.signal,
        });

        if (!resp.ok) {
            console.error(`[KaiCivitaiLoRA] HTTP ${resp.status}: ${await resp.text()}`);
            return;
        }

        const data = await resp.json();

        if (!data.success) {
            console.log(`[KaiCivitaiLoRA] API: ${data.error || "unknown"}`);
            node.civitai_cache = data.data || null;
        } else {
            node.civitai_cache = data.data;
            node.civitai_image_index = 0;
            node.civitai_nsfw_unblurred = {};
        }
        updateButtonLabel(node);
        updatePreviewContent(node);
    } catch (e) {
        if (e.name !== "AbortError") console.error(`[KaiCivitaiLoRA] Fetch failed:`, e);
    } finally {
        node.civitai_loading = false;
        node.civitai_abortController = null;
        updateButtonLabel(node);
    }
}

function updateButtonLabel(node, override) {
    if (override) { node.civitai_button.name = override; return; }
    node.civitai_button.name = node.civitai_cache ? "Refresh" : "Fetch Civitai Info";
}

function updatePreviewContent(node) {
    const c = node.civitai_cache;
    const { civitai_modelEl:modelEl, civitai_triggersHeaderEl:trigHeader, civitai_copyAllBtnEl:copyAllBtn,
            civitai_triggersEl:trig, civitai_descLabelEl:descLabel,
            civitai_descEl:descEl, civitai_jsonLabelEl:jsonLabel,
            civitai_jsonEl:jsonEl, civitai_previewEl:preview,
            civitai_previewImg:imgEl, civitai_previewNsfw:nsfw,
            civitai_previewPagination:pag, civitai_previewArrowL:al,
            civitai_previewArrowR:ar } = node;
    if (!modelEl || !trigHeader || !trig || !descEl || !jsonEl || !preview) return;

    // Base generation model line (first line, above the triggers)
    const baseModel = c?.baseModel || "";
    const modelType = c?.modelType || "";
    if (baseModel) {
        modelEl.style.display = "block";
        modelEl.textContent = `Base model: ${baseModel}${modelType ? ` · ${modelType}` : ""}`;
    } else if (modelType) {
        modelEl.style.display = "block";
        modelEl.textContent = `Model type: ${modelType}`;
    } else {
        modelEl.style.display = "none";
        modelEl.textContent = "";
    }

    // Triggers header + one clickable chip per comma-separated word
    const words = (c?.triggerWords || []).join(", ").split(",").map(s => s.trim()).filter(Boolean);
    // Checkpoints often have no trigger words: hide the whole triggers block then
    const showTriggers = !!c && words.length > 0;
    trigHeader.style.display = showTriggers ? "flex" : "none";
    copyAllBtn.style.display = showTriggers ? "inline-block" : "none";
    trig.style.display = showTriggers ? "block" : "none";
    trig.textContent = "";
    words.forEach((w, i) => {
        if (i > 0) trig.appendChild(document.createTextNode(", "));
        const chip = document.createElement("span");
        chip.textContent = w;
        chip.title = "Click to copy";
        chip.style.cssText =
            "display:inline-block;background:#2a2a2a;color:#ccc;padding:2px 8px;" +
            "border-radius:10px;cursor:pointer;user-select:none;";
        chip.addEventListener("click", () => { flash(chip); copyText(String(w)); });
        trig.appendChild(chip);
    });

    // Description preview (rendered Markdown, scrollable container)
    const desc = c?.description || "";
    if (desc) {
        descLabel.style.display = "block";
        descEl.style.display = "block";
        renderMarkdownInto(descEl, desc);
    } else {
        descLabel.style.display = "none";
        descEl.style.display = "none";
        descEl.textContent = "";
    }

    // JSON preview text block — collapsed unless the user expanded it
    if (c) {
        jsonLabel.style.display = "block";
        jsonLabel.textContent = (node.civitai_json_expanded ? "▼ JSON:" : "▶ JSON:");
        jsonEl.textContent = JSON.stringify(c, null, 2);
        jsonEl.style.display = node.civitai_json_expanded ? "block" : "none";
    } else {
        jsonLabel.style.display = "none";
        jsonEl.style.display = "none";
        jsonEl.textContent = "";
    }

    if (!c) { preview.style.display = "none"; return; }

    const images = c.images || [];
    if (!images.length) { preview.style.display = "none"; return; }

    preview.style.display = "flex";
    const idx = node.civitai_image_index || 0;
    const i = idx % images.length;
    const info = images[i];
    if (!info) return;

    pag.textContent = `${i + 1} / ${images.length}`;
    al.style.display = images.length > 1 ? "flex" : "none";
    ar.style.display = images.length > 1 ? "flex" : "none";

    const imgIdx = images.findIndex(im => im.url === info.url);
    if (imgIdx < 0) return;
    const mediaUrl = `${API_BASE}/image/${c.hash}/${imgIdx}`;
    const vid = node.civitai_previewVideo;
    // Real NSFW blur: the media element itself is blurred until the user clicks to reveal
    // (scale hides the transparent edges the blur leaves around the image)
    const nsfwHidden = !!(info.nsfw && !node.civitai_nsfw_unblurred[i]);
    const blur = nsfwHidden ? "blur(20px) saturate(0.5)" : "";
    const blurScale = nsfwHidden ? "scale(1.1)" : "";
    if (info.type === "video" || _isVideoUrl(info.url || "")) {
        imgEl.style.display = "none";
        imgEl.style.filter = "";
        imgEl.style.transform = "";
        vid.controls = true;
        if (vid.src !== mediaUrl) vid.src = mediaUrl;
        vid.style.display = "block";
        vid.style.filter = blur;
        vid.style.transform = blurScale;
        pag.style.display = "none"; // keep the pagination bar from covering the video controls
    } else {
        if (vid) { vid.style.display = "none"; vid.style.filter = ""; vid.style.transform = ""; }
        pag.style.display = "";
        const key = `${c.hash}_${imgIdx}`;
        let imgObj = _imageCache[key];
        if (!imgObj || !imgObj.complete) {
            imgObj = new Image();
            _setImageCache(key, imgObj);
            imgObj.src = mediaUrl;
        }
        imgEl.src = imgObj.src;
        imgEl.style.display = "";
        imgEl.style.filter = blur;
        imgEl.style.transform = blurScale;
    }
    nsfw.style.display = nsfwHidden ? "flex" : "none";
}

function _setImageCache(key, img) {
    if (!(key in _imageCache)) {
        _imageCacheKeys.push(key);
        if (_imageCacheKeys.length > MAX_IMAGE_CACHE) delete _imageCache[_imageCacheKeys.shift()];
    }
    _imageCache[key] = img;
}

// Copy the current carousel image to the clipboard as an image blob, so it can be
// pasted elsewhere in the UI as an image. Image clipboard writes require a
// ClipboardItem inside a user gesture (this runs from the click handler).
async function copyPreviewImage(node) {
    const c = node.civitai_cache;
    if (!c) return;
    const images = c.images || [];
    const i = (node.civitai_image_index || 0) % images.length;
    const info = images[i];
    if (!info || info.type === "video" || _isVideoUrl(info.url || "")) return;
    const imgIdx = images.findIndex(im => im.url === info.url);
    if (imgIdx < 0) return;
    const mediaUrl = `${API_BASE}/image/${c.hash}/${imgIdx}`;
    flash(node.civitai_previewEl, true); // ring feedback on attempt, like the trigger chips
    try {
        const resp = await fetch(mediaUrl);
        if (!resp.ok) return;
        const blob = await resp.blob();
        // Only image/* blobs are valid for image paste; anything else falls back to the URL text
        if (!blob.type.startsWith("image/")) {
            copyText(mediaUrl); // fallback: copy the image URL as text
            return;
        }
        if (navigator.clipboard?.write && typeof ClipboardItem !== "undefined") {
            // clipboard.write() only accepts image/png; re-encode jpeg/webp/... via canvas
            const writeBlob = blob.type === "image/png" ? blob : await _blobToPng(blob);
            await navigator.clipboard.write([new ClipboardItem({ "image/png": writeBlob })]);
        } else {
            copyText(mediaUrl); // fallback: copy the image URL as text
        }
    } catch (e) {
        console.error("[KaiCivitaiLoRA] Copy image failed:", e);
        copyText(mediaUrl); // still leave the image URL on the clipboard
    }
}

// Re-encode an image blob to PNG, the only MIME type clipboard.write() supports on write.
async function _blobToPng(blob) {
    const bmp = await createImageBitmap(blob);
    const canvas = document.createElement("canvas");
    canvas.width = bmp.width;
    canvas.height = bmp.height;
    canvas.getContext("2d").drawImage(bmp, 0, 0);
    bmp.close?.();
    return await new Promise((resolve, reject) => {
        canvas.toBlob(b => (b ? resolve(b) : reject(new Error("PNG encode failed"))), "image/png");
    });
}

function flash(el, ring) {
    if (el._flashTimer) clearTimeout(el._flashTimer);
    else { el._flashOrig = el.style.background; el._flashOrigOutline = el.style.outline; }
    el.style.background = "#4a8f4a";
    if (ring) el.style.outline = "2px solid #4a8f4a";
    el._flashTimer = setTimeout(() => {
        el.style.background = el._flashOrig;
        if (ring) el.style.outline = el._flashOrigOutline;
        el._flashTimer = null;
    }, 350);
}

function copyText(text) {
    if (!text) return;
    if (navigator.clipboard?.writeText) {
        navigator.clipboard.writeText(text).catch(() => _fallbackCopyText(text));
    } else {
        _fallbackCopyText(text);
    }
}

function _fallbackCopyText(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
}

// Embedded HTML handling: whitelist of tags we keep (anything else is unwrapped, content kept)
const _HTML_KEEP = new Set(["p","div","span","br","hr","b","strong","i","em","u","s","del","code","pre","blockquote","ul","ol","li","a","img","video","source","h1","h2","h3","h4","h5","h6","table","thead","tbody","tfoot","tr","td","th","details","summary","sub","sup","small"]);

// Identify video media dynamically from the URL (extension may be followed by ?query or #fragment)
function _isVideoUrl(url) {
    return /\.(mp4|webm|mov|m4v|ogv)(\?|#|$)/i.test(url);
}

const _MEDIA_STYLE_IMG = "max-width:100%;height:auto;display:block;margin:4px 0;border-radius:3px;";
const _MEDIA_STYLE_VIDEO = "min-width:300px;max-width:100%;max-height:200px;display:block;margin:4px 0;border-radius:3px;background:#000;";

function _createMediaEl(url, alt) {
    if (_isVideoUrl(url)) {
        const v = document.createElement("video");
        v.src = url;
        v.controls = true;
        v.preload = "metadata";
        v.style.cssText = _MEDIA_STYLE_VIDEO;
        return v;
    }
    const img = document.createElement("img");
    img.src = url;
    img.alt = alt || "";
    img.loading = "lazy";
    img.style.cssText = _MEDIA_STYLE_IMG;
    return img;
}
const _HTML_INLINE = new Set(["span","br","b","strong","i","em","u","s","del","code","a","img","sub","sup","small"]);
const _HTML_DROP = new Set(["script","style","iframe","object","embed","form","input","textarea","button","select","svg","math","link","meta","base","head","title"]);

function _copySafeAttrs(src, dst) {
    for (const attr of src.attributes) {
        const name = attr.name.toLowerCase();
        const val = attr.value;
        if (name.startsWith("on")) continue;
        if (name === "href" && src.tagName === "A" && /^(https?:\/\/|\/)/i.test(val)) {
            dst.href = val;
            dst.target = "_blank";
            dst.rel = "noopener noreferrer";
            dst.style.color = "#6cb6ff";
        } else if (name === "src" && (src.tagName === "IMG" || src.tagName === "VIDEO" || src.tagName === "SOURCE") && /^https?:\/\//i.test(val)) {
            dst.src = val;
            if (src.tagName === "IMG") {
                dst.loading = "lazy";
                dst.style.cssText = _MEDIA_STYLE_IMG;
            } else {
                dst.style.cssText = _MEDIA_STYLE_VIDEO;
            }
        } else if (name === "alt" && src.tagName === "IMG") {
            dst.alt = val;
        }
    }
    // Always give videos a player, even when the tag has no attributes (src comes from <source>)
    if (src.tagName === "VIDEO") { dst.controls = true; dst.preload = "metadata"; }
}

// Mount a parsed (inert) DOM node into `parent`, sanitized; text nodes get Markdown-inline treatment
function _mountHtml(srcNode, parent) {
    for (const child of srcNode.childNodes) {
        if (child.nodeType === 3) {
            _mdInline(parent, child.textContent);
        } else if (child.nodeType === 1) {
            const tag = child.tagName.toLowerCase();
            if (_HTML_DROP.has(tag)) continue;
            if (_HTML_KEEP.has(tag)) {
                const el = document.createElement(tag);
                _copySafeAttrs(child, el);
                parent.appendChild(el);
                _mountHtml(child, el);
            } else {
                _mountHtml(child, parent);
            }
        }
    }
}

// Append inline Markdown of `text` into `parent` as real DOM nodes (never innerHTML)
function _mdInline(parent, text) {
    const re = /`([^`]+)`|!\[([^\]]*)\]\(([^)\s]+)\)|\[([^\]]+)\]\(([^)\s]+)\)|\*\*([^*]+)\*\*|__([^_]+)__|\*([^*\n]+)\*|(?<!\w)_([^_\n]+)_(?!\w)|~~([^~]+)~~/g;
    let last = 0, m;
    const pushText = (s) => { if (s) parent.appendChild(document.createTextNode(s)); };
    while ((m = re.exec(text))) {
        pushText(text.slice(last, m.index));
        if (m[1] !== undefined) {
            const c = document.createElement("code");
            c.style.cssText = "background:#2a2a2a;padding:0 3px;border-radius:3px;";
            c.textContent = m[1];
            parent.appendChild(c);
        } else if (m[3] !== undefined) {
            if (/^https?:\/\//i.test(m[3])) parent.appendChild(_createMediaEl(m[3], m[2]));
            else pushText(m[2]);
        } else if (m[5] !== undefined) {
            if (/^(https?:\/\/|\/)/i.test(m[5])) {
                if (_isVideoUrl(m[5])) parent.appendChild(_createMediaEl(m[5], m[4]));
                else {
                    const a = document.createElement("a");
                    a.href = m[5];
                    a.target = "_blank";
                    a.rel = "noopener noreferrer";
                    a.style.color = "#6cb6ff";
                    a.textContent = m[4];
                    parent.appendChild(a);
                }
            } else {
                pushText(m[4]);
            }
        } else if (m[6] !== undefined || m[7] !== undefined) {
            const b = document.createElement("b");
            b.textContent = m[6] ?? m[7];
            parent.appendChild(b);
        } else if (m[8] !== undefined || m[9] !== undefined) {
            const i = document.createElement("i");
            i.textContent = m[8] ?? m[9];
            parent.appendChild(i);
        } else if (m[10] !== undefined) {
            const s = document.createElement("s");
            s.textContent = m[10];
            parent.appendChild(s);
        }
        last = m.index + m[0].length;
    }
    pushText(text.slice(last));
}

// Parse Markdown + embedded HTML and mount the result as DOM children of `container`
function renderMarkdownInto(container, md) {
    container.textContent = "";
    // Pull fenced code blocks out first so their content stays literal
    const codeBlocks = [];
    const src = String(md).replace(/```[^\n]*\n?([\s\S]*?)```/g, (m, code) => {
        codeBlocks.push(code.replace(/\n$/, ""));
        return `@@KAII_CODE_${codeBlocks.length - 1}@@`;
    });
    // DOMParser produces an inert document: scripts do not run, images do not load
    const doc = new DOMParser().parseFromString(src, "text/html");

    let para = null, paraLine = 0, listEl = null, listKind = null;
    const flushPara = () => { if (para) { container.appendChild(para); para = null; } paraLine = 0; };
    const closeList = () => { listEl = null; listKind = null; };
    const flushBlocks = () => { flushPara(); closeList(); };
    const ensurePara = () => { if (!para) { para = document.createElement("p"); para.style.cssText = "margin:4px 0;"; } };
    const mountCodeBlock = (i) => {
        const pre = document.createElement("pre");
        pre.style.cssText = "background:#111;padding:6px;margin:4px 0;border-radius:3px;overflow-x:auto;";
        const code = document.createElement("code");
        code.textContent = codeBlocks[i];
        pre.appendChild(code);
        container.appendChild(pre);
    };
    const mdLine = (line) => {
        const ph = line.match(/^@@KAII_CODE_(\d+)@@$/);
        if (ph) { flushBlocks(); mountCodeBlock(+ph[1]); return; }
        const h = line.match(/^(#{1,6})\s+(.*)$/);
        if (h) {
            flushBlocks();
            const el = document.createElement("h" + h[1].length);
            el.style.cssText = "margin:6px 0 2px;color:#ddd;";
            _mdInline(el, h[2]);
            container.appendChild(el);
            return;
        }
        if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
            flushBlocks();
            const hr = document.createElement("hr");
            hr.style.cssText = "border:none;border-top:1px solid #444;margin:6px 0;";
            container.appendChild(hr);
            return;
        }
        const ul = line.match(/^\s*[-*+]\s+(.*)$/);
        const ol = line.match(/^\s*\d+\.\s+(.*)$/);
        if (ul || ol) {
            flushPara();
            const kind = ul ? "ul" : "ol";
            if (listKind !== kind) {
                closeList();
                listEl = document.createElement(kind);
                listEl.style.cssText = "margin:4px 0;padding-left:18px;";
                container.appendChild(listEl);
                listKind = kind;
            }
            const li = document.createElement("li");
            _mdInline(li, (ul || ol)[1]);
            listEl.appendChild(li);
            return;
        }
        const bq = line.match(/^>\s?(.*)$/);
        if (bq) {
            flushBlocks();
            const q = document.createElement("blockquote");
            q.style.cssText = "margin:4px 0;padding:2px 8px;border-left:3px solid #555;color:#bbb;";
            _mdInline(q, bq[1]);
            container.appendChild(q);
            return;
        }
        if (line.trim() === "") { flushBlocks(); return; }
        ensurePara();
        if (paraLine > 0) para.appendChild(document.createElement("br"));
        _mdInline(para, line);
        paraLine++;
    };

    for (const child of doc.body.childNodes) {
        if (child.nodeType === 3) {
            child.textContent.split("\n").forEach(mdLine);
            continue;
        }
        if (child.nodeType !== 1) continue;
        const tag = child.tagName.toLowerCase();
        if (_HTML_DROP.has(tag)) continue;
        if (!_HTML_KEEP.has(tag)) {
            _mountHtml(child, para || container); // unwrap unknown tags, keep content
            continue;
        }
        if (_HTML_INLINE.has(tag) && para) {
            const el = document.createElement(tag);
            _copySafeAttrs(child, el);
            para.appendChild(el);
            _mountHtml(child, el);
            paraLine = 0;
        } else {
            flushBlocks();
            const el = document.createElement(tag);
            _copySafeAttrs(child, el);
            container.appendChild(el);
            _mountHtml(child, el);
        }
    }
    flushBlocks();
}
