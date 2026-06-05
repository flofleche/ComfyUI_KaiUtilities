import { app } from "../../scripts/app.js";

const EXTENSION_NAME = "ComfyUI.KaiCivitaiLoRA";
const API_BASE = "/kai/civitai";
const PREVIEW_HEIGHT = 200;
const MAX_IMAGE_CACHE = 50;
const _imageCacheKeys = [];
const _imageCache = {};

app.registerExtension({
    name: EXTENSION_NAME,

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
        if (nodeData.name !== "KaiCivitaiLoRALoader") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function() {
            onNodeCreated?.apply(this, arguments);
            addCivitaiWidgets(this);
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function(o) {
            onConfigure?.apply(this, arguments);
            this.civitai_cache = o.civitai_cache || null;
            this.civitai_image_index = o.civitai_image_index || 0;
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

function addCivitaiWidgets(node) {
    node.civitai_cache = null;
    node.civitai_image_index = 0;
    node.civitai_loading = false;
    node.civitai_nsfw_unblurred = {};

    // Fetch / Refresh button
    node.civitai_button = node.addWidget("button", "fetch", "Fetch Civitai Info", () => {
        doFetch(node, node.civitai_cache !== null);
    }, { serialize: false });

    // Button hover highlight
    const btnEl = node.civitai_button?.inputEl || node.civitai_button?.element;
    if (btnEl) {
        btnEl.style.transition = "filter 0.15s ease";
        btnEl.addEventListener("mouseenter", () => { btnEl.style.filter = "brightness(1.3)"; btnEl.style.cursor = "pointer"; });
        btnEl.addEventListener("mouseleave", () => { btnEl.style.filter = "brightness(1.0)"; });
    }

    // LoRA dropdown change → reset cache
    const loraWidget = node.widgets.find(w => w.name === "lora_name");
    if (loraWidget) {
        const orig = loraWidget.callback;
        loraWidget.callback = function(v) {
            orig?.apply(this, arguments);
            if (node.civitai_lastLora !== v) {
                node.civitai_lastLora = v;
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

    // Triggers display
    const triggersEl = document.createElement("div");
    triggersEl.style.cssText =
        "background:#2a2a2a;color:#aaa;font:12px sans-serif;padding:4px 6px;margin:2px 0;" +
        "min-height:20px;max-height:52px;overflow-y:auto;border-radius:3px;" +
        "word-break:break-word;white-space:pre-wrap;";
    domContainer.appendChild(triggersEl);

    // Preview area
    const preview = document.createElement("div");
    preview.style.cssText =
        "background:#1a1a1a;border-radius:4px;margin:4px 0;" +
        `height:${PREVIEW_HEIGHT}px;position:relative;overflow:hidden;` +
        "display:none;align-items:center;justify-content:center;";

    const img = document.createElement("img");
    img.style.cssText = "max-width:100%;max-height:100%;object-fit:contain;";
    preview.appendChild(img);

    const nsfw = document.createElement("div");
    nsfw.style.cssText =
        "display:none;position:absolute;inset:0;background:rgba(255,0,0,0.15);" +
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

    // Click handler for pagination + NSFW toggle
    preview.addEventListener("click", (e) => {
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
        } else if (imgs[i]?.nsfw) {
            node.civitai_nsfw_unblurred[i] = !node.civitai_nsfw_unblurred[i];
            updatePreviewContent(node);
        }
    });

    // Store refs
    node.civitai_triggersEl = triggersEl;
    node.civitai_previewEl = preview;
    node.civitai_previewImg = img;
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

async function doFetch(node, force) {
    if (node.civitai_loading) return;
    const loraWidget = node.widgets.find(w => w.name === "lora_name");
    if (!loraWidget?.value) return;

    if (node.civitai_abortController) node.civitai_abortController.abort();
    node.civitai_abortController = new AbortController();

    node.civitai_loading = true;
    updateButtonLabel(node, "Loading...");

    try {
        const resp = await fetch(`${API_BASE}/fetch`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ lora_name: loraWidget.value, force }),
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
    const { civitai_triggersEl:trig, civitai_previewEl:preview,
            civitai_previewImg:imgEl, civitai_previewNsfw:nsfw,
            civitai_previewPagination:pag, civitai_previewArrowL:al,
            civitai_previewArrowR:ar } = node;
    if (!trig || !preview) return;

    // Triggers
    const words = c?.triggerWords || [];
    trig.textContent = words.length ? "Triggers: " + words.join(", ") : "";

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
    const key = `${c.hash}_${imgIdx}`;
    let imgObj = _imageCache[key];
    if (!imgObj || !imgObj.complete) {
        imgObj = new Image();
        _setImageCache(key, imgObj);
        imgObj.src = `${API_BASE}/image/${c.hash}/${imgIdx}`;
    }
    imgEl.src = imgObj.src;
    nsfw.style.display = (info.nsfw && !node.civitai_nsfw_unblurred[i]) ? "flex" : "none";
}

function _setImageCache(key, img) {
    if (!(key in _imageCache)) {
        _imageCacheKeys.push(key);
        if (_imageCacheKeys.length > MAX_IMAGE_CACHE) delete _imageCache[_imageCacheKeys.shift()];
    }
    _imageCache[key] = img;
}
