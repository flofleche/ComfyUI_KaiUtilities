import { app } from "../../scripts/app.js";

// Shared Civitai panel for the Kai loader nodes. Each entry file
// (kai_civitai_lora.js / kai_civitai_diffusion.js) calls registerCivitaiPanel()
// with its own extension name, node name, widget name and fetch endpoint.
// Metadata source: "civitai" (default) or "huggingface", persisted globally in
// localStorage. All POST bodies carry `source`; cache/media URLs are served
// from /kai/{source}/... (one disk cache directory per source).
const SOURCE_LS_KEY = "kai_panel_source";
const SOURCES = { civitai: "Civitai", huggingface: "HuggingFace" };
const DEFAULT_SOURCE = "civitai";
function getSource(node) { return node?.civitai_source || DEFAULT_SOURCE; }
function sourceLabel(node) { return SOURCES[getSource(node)] || SOURCES[DEFAULT_SOURCE]; }
function withSource(node, payload) { return Object.assign({ source: getSource(node) }, payload); }
const PREVIEW_HEIGHT = 200;
const MAX_IMAGE_CACHE = 50;
const _imageCacheKeys = [];
const _imageCache = {};

// Per-endpoint cache of the class-filter payloads ({files: [{name, base}]})
const _typesCache = {};

// Single source for all keyboard shortcuts: the help box, the fullscreen hint
// bar and tooltips are all rendered from this array
const SHORTCUTS = [
    { keys: "←/→", label: "Previous / next image", short: "image" },
    { keys: "Alt+←/→", label: "Previous / next model", short: "model" },
    { keys: "Alt+Shift+←/→", label: "Previous / next class", short: "class" },
    { keys: "F", label: "Fullscreen image", short: "fullscreen image" },
    { keys: "D", label: "Fullscreen description", short: "fullscreen text" },
    { keys: "Alt+N", label: "Toggle blur on current image", short: "blur image" },
    { keys: "Ctrl+Alt+N", label: "Toggle global blur (resets overlays)", short: "blur all" },
    { keys: "Esc", label: "Exit fullscreen", short: "exit" },
];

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

        _installKaiKeyHook();

        // Selecting the node in the graph focuses its carousel preview frame,
        // so arrow keys drive the carousel immediately
        const canvas = app.canvas;
        if (canvas && !canvas._kaiFocusHooked) {
            canvas._kaiFocusHooked = true;
            const origSel = canvas.onNodeSelected;
            canvas.onNodeSelected = function(node) {
                origSel?.apply(this, arguments);
                _kaiActiveNode = node?.civitai_previewEl ? node : null;
                // Don't steal focus while a fullscreen overlay is open
                if (_fsOverlay && _fsOverlay.style.display === "flex") return;
                if (node?.civitai_previewEl) node.civitai_previewEl.focus();
            };
        }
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
            this.civitai_keys_expanded = o.civitai_keys_expanded || false;
            this.civitai_nsfw_unblurred = {};
            this.civitai_nsfw_blur = o.civitai_nsfw_blur !== false;
            const afToggle = this.widgets?.find(w => w.name === "auto-fetch on switch");
            if (afToggle) this.civitai_autoFetch = !!afToggle.value;
            updateButtonLabel(this);
            // Deferred: onConfigure can fire before onNodeCreated, when widgets
            // may not exist yet. Re-align the derived state with the restored
            // widget values first (the core restores widget values by direct
            // assignment, without firing their callbacks), then auto-display
            // the disk cache on load; never auto-fetch from the internet.
            setTimeout(() => {
                reapplySavedState(this, opts);
                if (!this.civitai_cache) autoLoadCache(this, opts);
            }, 0);
            if (this.civitai_domWidget) updatePreviewContent(this);
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function() {
            if (this.civitai_abortControllers) {
                for (const c of this.civitai_abortControllers) c.abort();
            }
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
    node.civitai_opts = opts;
    node.civitai_cache = null;
    node.civitai_image_index = 0;
    node.civitai_loadingCount = 0;
    node.civitai_abortControllers = new Set();
    node.civitai_nsfw_unblurred = {};
    node.civitai_json_expanded = false;
    node.civitai_keys_expanded = false;
    node.civitai_nsfw_blur = true;

    // Main switch at the top of the widget list: when ON, changing the model
    // starts a fetch automatically (disk cache first, then Civitai internet).
    // In-flight fetches are never aborted on switch and always land in the cache.
    node.civitai_autoFetch = node.civitai_autoFetch ?? false;
    const autoFetchToggle = node.addWidget("toggle", "auto-fetch on switch", node.civitai_autoFetch, (v) => {
        node.civitai_autoFetch = v;
    });
    node.widgets.unshift(autoFetchToggle);

    // Pre-cache button on top: fetch every model of the dropdown in the
    // background (max 3 at a time, cache-first) and fill the disk cache
    node.civitai_precaching = false;
    node.civitai_precacheBtn = node.addWidget("button", "pre-cache all", "Pre-cache all", () => {
        startPrecache(node, opts);
    });
    node.widgets.unshift(node.civitai_precacheBtn);

    // Fetch / Refresh button
    node.civitai_button = node.addWidget("button", "fetch", "Fetch Civitai Info", () => {
        doFetch(node, node.civitai_cache !== null, opts);
    }, { serialize: false });

    // Clear cache button: wipes the disk cache entry (metadata JSON + preview
    // images) of the selected model for the active source. The SHA256 stays in
    // cache/hashes.json, so the next fetch does not re-hash the file.
    node.civitai_clearBtn = node.addWidget("button", "clear_cache", "Clear cache", () => {
        doClear(node, opts);
    }, { serialize: false });

    // Clear orphan cache button: global — deletes cache entries (all sources) whose
    // hash matches no existing model file, and prunes dead path:mtime keys from
    // cache/hashes.json. Needed after deleting/moving model files.
    node.civitai_orphansBtn = node.addWidget("button", "clear_orphans", "Clear orphan cache", () => {
        doClearOrphans(node, opts);
    }, { serialize: false });

    // Metadata source selector (Civitai / Hugging Face), persisted globally.
    // Switching source reloads the disk cache, class filter and media of that source.
    node.civitai_source = (() => {
        try { return localStorage.getItem(SOURCE_LS_KEY) || DEFAULT_SOURCE; } catch (e) { return DEFAULT_SOURCE; }
    })();
    const sourceWidget = node.addWidget("combo", "source", SOURCES[node.civitai_source] || SOURCES[DEFAULT_SOURCE], (v) => {
        node.civitai_source = v === SOURCES.huggingface ? "huggingface" : "civitai";
        try { localStorage.setItem(SOURCE_LS_KEY, node.civitai_source); } catch (e) { /* private mode */ }
        node.civitai_cache = null;
        node.civitai_image_index = 0;
        node.civitai_nsfw_unblurred = {};
        updateButtonLabel(node);
        updatePreviewContent(node);
        autoLoadCache(node, opts);
        loadClassFilter(node, opts);
    }, { values: Object.values(SOURCES) });
    const btnIdx = node.widgets.indexOf(node.civitai_button);
    if (btnIdx >= 0) node.widgets.splice(btnIdx + 1, 0, sourceWidget);
    else node.widgets.push(sourceWidget);
    updateButtonLabel(node);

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
                _kaiActiveNode = node; // keep keyboard ownership after switching model
                node.civitai_lastModel = v;
                // Keep the unfiltered model list fresh for the class filter —
                // only while no filter is active, otherwise we'd capture the
                // filtered list and shrink the universe
                if (!node.civitai_classFilter || node.civitai_classFilter === "All classes") {
                    node.civitai_allModelValues = (modelWidget.options?.values || []).filter(x => typeof x === "string" && x);
                }
                node.civitai_cache = null;
                node.civitai_image_index = 0;
                node.civitai_nsfw_unblurred = {};
                updateButtonLabel(node);
                updatePreviewContent(node);
                // Auto-display the newly selected model if it has a disk cache.
                // With "auto-fetch on switch" ON, go further and fetch from
                // Civitai on a cache miss. Either way, any in-flight fetch for
                // the previous model keeps running in the background and still
                // gets cached.
                if (node.civitai_autoFetch) doFetch(node, false, opts);
                else autoLoadCache(node, opts);
            }
        };
        // Watch the model list itself: on workflow reload the full list is
        // assigned asynchronously (after onConfigure), which would bypass
        // applyClassFilter — re-apply the saved filter whenever a new list lands.
        hookModelWidgetValues(node, modelWidget);
    }

    // DOM widget for triggers + preview (uses addDOMWidget – works in V1 + Vue V2)
    const domContainer = document.createElement("div");
    domContainer.style.cssText = "margin:4px 0;";
    // Any interaction inside the node's panel focuses the carousel frame,
    // so keyboard shortcuts (arrows/F/D/N) work immediately afterwards
    domContainer.addEventListener("pointerdown", () => {
        _kaiActiveNode = node;
        node.civitai_previewEl?.focus();
    });

    // Native combo widget (same picker style as the main model one) placed right
    // after the model widget: filters the main list by base model class.
    // Defaults to "All classes" = current behaviour. Classes come from the disk
    // cache via the backend; files without cached metadata are "unknown".
    const classWidget = node.addWidget("combo", "class_filter", "All classes", (v) => {
        node.civitai_classFilter = v;
        applyClassFilter(node);
    }, { values: ["All classes"] });
    const modelWidget0 = node.widgets.find(w => w.name === opts.widgetName);
    const mwIdx = node.widgets.indexOf(modelWidget0);
    if (mwIdx >= 0) node.widgets.splice(mwIdx + 1, 0, classWidget);
    else node.widgets.push(classWidget);
    node.civitai_classWidget = classWidget;
    loadClassFilter(node, opts);

    // Transient fetch status hint: "Fetching..." while the job runs, a red error
    // message if the network call fails, a short confirmation on success
    const statusEl = document.createElement("div");
    statusEl.style.cssText = "display:none;font:11px sans-serif;padding:2px;color:#888;";
    domContainer.appendChild(statusEl);

    // Pre-cache progress bar + detail line (percent, currently fetching, errors)
    const preBarWrap = document.createElement("div");
    preBarWrap.style.cssText = "display:none;margin:2px 0;";
    const preBarTrack = document.createElement("div");
    preBarTrack.style.cssText = "height:8px;background:#2a2a2a;border-radius:3px;overflow:hidden;";
    const preBarInner = document.createElement("div");
    preBarInner.style.cssText = "height:100%;width:0%;background:#4caf50;transition:width 0.2s;";
    preBarTrack.appendChild(preBarInner);
    preBarWrap.appendChild(preBarTrack);
    const preLabel = document.createElement("div");
    preLabel.style.cssText = "color:#888;font:11px sans-serif;padding:2px;word-break:break-word;";
    preBarWrap.appendChild(preLabel);
    domContainer.appendChild(preBarWrap);

    // Base generation model line (Civitai "baseModel", e.g. SDXL 1.0, Pony, Flux.1 D) — first line, above triggers
    const modelRow = document.createElement("div");
    modelRow.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:6px;";
    const modelEl = document.createElement("div");
    modelEl.style.cssText =
        "display:none;color:#aaa;font:11px sans-serif;padding:2px 2px;word-break:break-word;";
    modelRow.appendChild(modelEl);

    // Direct link to the Civitai model/LoRA page, opened in a new tab
    const modelLink = document.createElement("a");
    modelLink.textContent = "View on Civitai";
    modelLink.target = "_blank";
    modelLink.rel = "noopener noreferrer";
    modelLink.style.cssText =
        "display:none;color:#6cb6ff;font:11px sans-serif;padding:2px;white-space:nowrap;" +
        "text-decoration:underline;cursor:pointer;";
    modelLink.addEventListener("pointerdown", (e) => e.stopPropagation());
    modelRow.appendChild(modelLink);

    domContainer.appendChild(modelRow);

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
        "color:#888;font:11px sans-serif;padding:2px 2px;display:none;cursor:pointer;user-select:none;" +
        "align-items:center;justify-content:space-between;";
    descLabel.title = "Click to expand/collapse · D fullscreen";
    descLabel.appendChild(document.createTextNode("Description:"));

    // Enlarge button on the top-right of the description frame → fullscreen overlay
    const descFullBtn = document.createElement("span");
    descFullBtn.textContent = "⤢";
    descFullBtn.title = "Fullscreen description (D)";
    descFullBtn.style.cssText = "cursor:pointer;color:#888;font-size:13px;padding:0 2px;";
    const openDescFullscreen = () => {
        // Reads the cache fresh on every render so model switches are reflected
        const renderDesc = (content) => {
            const c = node.civitai_cache;
            if (!c?.description) return;
            // Same Markdown rendering as the minified description block. No inner
            // max-height/overflow: the focused fullscreen content (content) is the
            // scroll container, so arrow keys scroll the text directly.
            const desc = document.createElement("div");
            desc.style.cssText = "color:#ccc;font:13px sans-serif;max-width:80vw;" +
                "padding:12px;background:#1a1a1a;border-radius:4px;word-break:break-word;";
            content.appendChild(desc);
            renderMarkdownInto(desc, c.description);
            // Force wrapping everywhere, including pre/code blocks, so long
            // lines never create horizontal overflow
            desc.style.overflowWrap = "anywhere";
            for (const el of desc.querySelectorAll("pre, code, a")) {
                el.style.whiteSpace = "pre-wrap";
                el.style.overflowWrap = "anywhere";
                el.style.wordBreak = "break-word";
            }
        };
        openFullscreen(renderDesc, () => {
            if (_fsContent && _fsNode === node) {
                _fsContent.innerHTML = "";
                renderDesc(_fsContent);
            }
        }, null, node, "text");
    };
    descFullBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        openDescFullscreen();
    });
    descLabel.appendChild(descFullBtn);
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

    // Global NSFW controls: blur on/off for the whole carousel + reset link to
    // re-overlay every image the user has revealed by clicking.
    const nsfwBar = document.createElement("div");
    nsfwBar.style.cssText =
        "display:none;align-items:center;gap:8px;font:11px sans-serif;color:#888;" +
        "padding:2px 2px;user-select:none;";
    nsfwBar.addEventListener("pointerdown", (e) => e.stopPropagation());

    const blurLabel = document.createElement("label");
    blurLabel.style.cssText = "display:flex;align-items:center;gap:4px;cursor:pointer;";
    const blurToggle = document.createElement("input");
    blurToggle.type = "checkbox";
    blurToggle.checked = node.civitai_nsfw_blur !== false;
    blurToggle.addEventListener("change", () => {
        node.civitai_nsfw_blur = blurToggle.checked;
        updatePreviewContent(node);
    });
    blurLabel.appendChild(blurToggle);
    blurLabel.appendChild(document.createTextNode("NSFW blur"));
    nsfwBar.appendChild(blurLabel);

    const resetOverlays = document.createElement("span");
    resetOverlays.textContent = "reset overlays";
    resetOverlays.title = "Re-apply the NSFW overlay on all revealed images";
    resetOverlays.style.cssText = "color:#6cb6ff;cursor:pointer;text-decoration:underline;";
    resetOverlays.addEventListener("click", (e) => {
        e.stopPropagation();
        // Reset also forces the global blur back ON, so every NSFW image is overlaid again
        node.civitai_nsfw_blur = true;
        if (node.civitai_nsfwBlurToggle) node.civitai_nsfwBlurToggle.checked = true;
        node.civitai_nsfw_unblurred = {};
        updatePreviewContent(node);
    });
    nsfwBar.appendChild(resetOverlays);

    domContainer.appendChild(nsfwBar);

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

    // Tiny red square with "N" on the upper-left, only on NSFW-classified images
    // (persistent marker, independent of blur/reveal state)
    const nsfwDot = document.createElement("div");
    nsfwDot.textContent = "N";
    nsfwDot.style.cssText =
        "display:none;position:absolute;top:4px;left:4px;width:14px;height:14px;" +
        "background:#ff0000;color:#fff;font:bold 10px sans-serif;line-height:14px;text-align:center;" +
        "border-radius:2px;z-index:4;pointer-events:none;";
    preview.appendChild(nsfwDot);

    // Blue tag with the base model class (Flux.1 D, SDXL 1.0, ...) on the
    // upper-left, shifted right when the red N tag is also shown
    const classTag = document.createElement("div");
    classTag.style.cssText =
        "display:none;position:absolute;top:4px;left:4px;max-width:60%;overflow:hidden;" +
        "text-overflow:ellipsis;white-space:nowrap;background:#2d6cdf;color:#fff;" +
        "font:bold 9px sans-serif;padding:2px 6px;border-radius:2px;z-index:4;pointer-events:none;";
    preview.appendChild(classTag);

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

    // Enlarge button on the top-right of the carousel frame → fullscreen overlay
    const previewFullBtn = document.createElement("div");
    previewFullBtn.textContent = "⤢";
    previewFullBtn.title = "Fullscreen preview (F)";
    previewFullBtn.style.cssText =
        "position:absolute;top:2px;right:2px;z-index:5;width:22px;height:22px;display:none;" +
        "align-items:center;justify-content:center;background:rgba(0,0,0,0.5);color:#fff;" +
        "font-size:13px;cursor:pointer;border-radius:3px;";
    previewFullBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    const openPreviewFullscreen = () => {
        // Renders the current carousel index into the fullscreen content,
        // with the same NSFW behaviour as the tiny carousel. Reads the cache
        // fresh on every render so model switches are reflected immediately.
        const renderFs = (content) => {
            const c = node.civitai_cache;
            if (!c?.images?.length) return;
            const images = c.images;
            const i = (node.civitai_image_index || 0) % images.length;
            const info = images[i];
            if (!info) return;
            const imgIdx = images.findIndex(im => im.url === info.url);
            if (imgIdx < 0) return;
            const mediaUrl = `/kai/${c && c.source ? c.source : getSource(node)}/image/${c.hash}/${imgIdx}`;
            const nsfwHidden = !!(node.civitai_nsfw_blur !== false && info.nsfw && !node.civitai_nsfw_unblurred[i]);
            let media;
            if (info.type === "video" || _isVideoUrl(info.url || "")) {
                media = document.createElement("video");
                media.src = mediaUrl;
                media.controls = true;
                media.autoplay = true;
                media.style.cssText = "max-width:95vw;max-height:90vh;background:#000;";
            } else {
                media = document.createElement("img");
                media.src = mediaUrl;
                media.style.cssText = "max-width:95vw;max-height:90vh;object-fit:contain;";
            }
            content.appendChild(media);
            // Same red "N" marker as the minified carousel
            if (info.nsfw) {
                const dot = document.createElement("div");
                dot.textContent = "N";
                dot.style.cssText = "position:fixed;top:14px;left:14px;width:22px;height:22px;" +
                    "background:#ff0000;color:#fff;font:bold 14px sans-serif;line-height:22px;text-align:center;" +
                    "border-radius:3px;z-index:100001;pointer-events:none;";
                content.appendChild(dot);
            }
            // Same blue base-class tag, next to the N marker when present,
            // with the model name after a " - " in a lighter font
            if (c.baseModel) {
                const tag = document.createElement("div");
                tag.style.cssText = "position:fixed;top:14px;left:" + (info.nsfw ? "44px" : "14px") + ";" +
                    "max-width:50vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" +
                    "background:#2d6cdf;color:#fff;font:bold 11px sans-serif;padding:3px 8px;border-radius:3px;" +
                    "z-index:100001;pointer-events:none;";
                tag.appendChild(document.createTextNode(c.baseModel));
                if (c.modelName || c.name) {
                    const sep = document.createElement("span");
                    sep.textContent = " - ";
                    sep.style.cssText = "font-weight:normal;opacity:0.85;";
                    const nm = document.createElement("span");
                    nm.textContent = c.modelName || c.name;
                    nm.style.cssText = "font-weight:normal;color:rgba(255,255,255,0.75);";
                    tag.appendChild(sep);
                    tag.appendChild(nm);
                }
                content.appendChild(tag);
            }
            if (nsfwHidden) {
                // Stronger blur in fullscreen than the minified carousel (20px there)
                media.style.filter = "blur(40px) saturate(0.4)";
                media.style.transform = "scale(1.15)";
                media.style.cursor = "pointer";
                const badge = document.createElement("div");
                badge.style.cssText = "position:fixed;inset:0;display:flex;align-items:center;justify-content:center;pointer-events:none;";
                badge.innerHTML = '<span style="background:rgba(255,0,0,0.8);color:#fff;padding:4px 12px;border-radius:3px;font:bold 14px sans-serif;">NSFW</span>';
                content.appendChild(badge);
                // Click to reveal, exactly like the carousel — stays in sync both ways
                media.addEventListener("click", (ev) => {
                    ev.stopPropagation();
                    node.civitai_nsfw_unblurred[i] = true;
                    media.style.filter = "";
                    media.style.transform = "";
                    badge.remove();
                    updatePreviewContent(node);
                });
            }
            // Prev / next arrows in fullscreen, same cycling as the minified carousel
            if (images.length > 1) {
                const mkArrow = (label, dir) => {
                    const a = document.createElement("div");
                    a.textContent = label;
                    a.style.cssText = "position:fixed;top:50%;transform:translateY(-50%);" +
                        (dir < 0 ? "left:12px;" : "right:12px;") +
                        "color:#fff;font-size:26px;cursor:pointer;background:rgba(0,0,0,0.4);" +
                        "padding:10px 14px;border-radius:4px;user-select:none;z-index:100000;";
                    a.addEventListener("click", (ev) => {
                        ev.stopPropagation();
                        nav(dir);
                    });
                    return a;
                };
                content.appendChild(mkArrow("◀", -1));
                content.appendChild(mkArrow("▶", 1));
            }
        };

        const nav = (dir) => {
            navigateCarousel(node, dir);
            if (_fsRerender) _fsRerender();
        };

        openFullscreen(renderFs, () => {
            if (_fsContent) {
                _fsContent.innerHTML = "";
                renderFs(_fsContent);
            }
        }, nav, node, "media");
    };
    previewFullBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        openPreviewFullscreen();
    });
    preview.appendChild(previewFullBtn);

    domContainer.appendChild(preview);

    // Shortcuts help box: responsive grid (auto-fit → spreads into columns on
    // wide nodes, stacks into one column when narrow), collapsible
    const keysLabel = document.createElement("div");
    keysLabel.style.cssText = "color:#9a9a9a;font:11px sans-serif;padding:2px 2px;cursor:pointer;user-select:none;";
    keysLabel.textContent = "▶ Shortcuts:";
    keysLabel.addEventListener("click", () => {
        node.civitai_keys_expanded = !node.civitai_keys_expanded;
        keysLabel.textContent = (node.civitai_keys_expanded ? "▼" : "▶") + " Shortcuts:";
        keysBox.style.display = node.civitai_keys_expanded ? "grid" : "none";
        flash(keysLabel);
    });
    domContainer.appendChild(keysLabel);

    const keysBox = document.createElement("div");
    keysBox.style.cssText =
        "display:none;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:5px 12px;" +
        "background:#1a1a1a;border-radius:4px;padding:6px;margin:2px 0;";
    for (const sc of SHORTCUTS) {
        const cell = document.createElement("div");
        cell.style.cssText = "display:flex;align-items:center;gap:6px;min-width:0;";
        const code = document.createElement("code");
        code.textContent = sc.keys;
        code.style.cssText = "background:#2a2a2a;border:1px solid #444;border-radius:3px;padding:1px 6px;" +
            "font:bold 11px monospace;color:#9cdcfe;white-space:nowrap;";
        const lbl = document.createElement("span");
        lbl.textContent = sc.label;
        lbl.style.cssText = "color:#ccc;font:bold 11px sans-serif;";
        cell.appendChild(code);
        cell.appendChild(lbl);
        keysBox.appendChild(cell);
    }
    domContainer.appendChild(keysBox);

    // Pointer handler for pagination + NSFW reveal + copy image to clipboard.
    // pointerdown (not click): the app layer can swallow click on DOM widgets, pointerdown always reaches us.
    preview.title = "Click image: copy · click NSFW: reveal · ←/→ navigate · Alt+←/→ model · Alt+Shift+←/→ class · F fullscreen · Alt+N blur/unblur image · Ctrl+Alt+N global blur on/off (resets overlays)";
    preview.tabIndex = -1; // focusable so arrow keys work on the minified carousel
    preview.addEventListener("pointerdown", (e) => {
        preview.focus();
        const c = node.civitai_cache;
        if (!c) return;
        const imgs = c.images || [];
        if (!imgs.length) return;
        const rect = preview.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const i = node.civitai_image_index || 0;
        if (imgs.length > 1 && mx < 30) {
            navigateCarousel(node, -1);
        } else if (imgs.length > 1 && mx > rect.width - 30) {
            navigateCarousel(node, 1);
        } else if (node.civitai_nsfw_blur !== false && imgs[i]?.nsfw && !node.civitai_nsfw_unblurred[i]) {
            node.civitai_nsfw_unblurred[i] = true;
            updatePreviewContent(node);
        } else {
            copyPreviewImage(node);
        }
    });

    // Keyboard on the focused preview frame: arrows navigate, F = fullscreen image,
    // D = fullscreen description
    preview.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
            e.stopPropagation();
            e.preventDefault();
            if (e.altKey && e.shiftKey && !e.ctrlKey && !e.metaKey) navigateClassFilter(node, e.key === "ArrowLeft" ? -1 : 1);
            else if (e.altKey && !e.ctrlKey && !e.metaKey) navigateModelWidget(node, e.key === "ArrowLeft" ? -1 : 1);
            else navigateCarousel(node, e.key === "ArrowLeft" ? -1 : 1);
        } else if (e.key === "f" || e.key === "F") {
            e.stopPropagation();
            e.preventDefault();
            openPreviewFullscreen();
        } else if (e.key === "d" || e.key === "D") {
            e.stopPropagation();
            e.preventDefault();
            openDescFullscreen();
        } else if (e.key === "n" || e.key === "N") {
            e.stopPropagation();
            e.preventDefault();
            if (e.altKey && !e.ctrlKey && !e.metaKey) unblurCurrentImage(node);
            else if ((e.ctrlKey || e.metaKey) && e.altKey) toggleGlobalBlur(node);
        }
    });

    // Arrow keys also navigate when the node itself is the focused/selected node
    // in the graph (fullscreen overlay keeps its own handler and is skipped here)
    document.addEventListener("keydown", (e) => {
        const isArrow = e.key === "ArrowLeft" || e.key === "ArrowRight";
        const isFsKey = e.key === "f" || e.key === "F" || e.key === "d" || e.key === "D";
        const isN = e.key === "n" || e.key === "N";
        if (!isArrow && !isFsKey && !isN) return;
        // Never steal keys from text inputs / editable areas
        if (e.target?.tagName === "INPUT" || e.target?.tagName === "TEXTAREA" || e.target?.isContentEditable) return;
        if (_fsOverlay && _fsOverlay.style.display === "flex") return;
        if (isArrow && (node.civitai_cache?.images || []).length < 2) return;
        const canvas = app.canvas;
        const selected = node.selected === true ||
            (canvas?.selected_nodes && Object.values(canvas.selected_nodes).includes(node)) ||
            (canvas?.selectedNodes && Object.values(canvas.selectedNodes).includes(node));
        const focused = canvas?.node_focus === node;
        if (!selected && !focused) return;
        e.preventDefault();
        if (isArrow && e.altKey && e.shiftKey && !e.ctrlKey && !e.metaKey) {
            navigateClassFilter(node, e.key === "ArrowLeft" ? -1 : 1);
        } else if (isArrow && e.altKey && !e.ctrlKey && !e.metaKey) {
            navigateModelWidget(node, e.key === "ArrowLeft" ? -1 : 1);
        } else if (isArrow) {
            navigateCarousel(node, e.key === "ArrowLeft" ? -1 : 1);
        } else if (isN) {
            if (e.altKey && !e.ctrlKey && !e.metaKey) unblurCurrentImage(node);
            else if ((e.ctrlKey || e.metaKey) && e.altKey) toggleGlobalBlur(node);
        } else if (e.key === "f" || e.key === "F") {
            openPreviewFullscreen();
        } else {
            openDescFullscreen();
        }
    });

    // Store refs
    node.civitai_statusEl = statusEl;
    node.civitai_precacheBarWrap = preBarWrap;
    node.civitai_precacheBarInner = preBarInner;
    node.civitai_precacheLabel = preLabel;
    node.civitai_modelEl = modelEl;
    node.civitai_modelLinkEl = modelLink;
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
    node.civitai_nsfwDot = nsfwDot;
    node.civitai_classTag = classTag;
    node.civitai_nsfwBar = nsfwBar;
    node.civitai_nsfwBlurToggle = blurToggle;
    node.civitai_nsfwReset = resetOverlays;
    node.civitai_previewPagination = pagination;
    node.civitai_previewArrowL = arrowL;
    node.civitai_previewArrowR = arrowR;
    node.civitai_previewFullBtn = previewFullBtn;
    node.civitai_descFullBtn = descFullBtn;

    // Register as DOM widget – the frontend places it automatically
    node.civitai_domWidget = node.addDOMWidget("civitai_info", "custom", domContainer, {
        getMinHeight() { return PREVIEW_HEIGHT + 30; },
        serialize: false,
    });

    // Populate with cached data restored from workflow (onConfigure fires before onNodeCreated)
    updatePreviewContent(node);

    // If a model is already selected (fresh node or restored workflow), auto-display
    // its disk cache — no internet, no button click needed
    autoLoadCache(node, opts);

    node.setSize(node.computeSize());
}

// Pre-cache every model of the node's dropdown in a background job, max 3
// concurrent fetches, cache-first (already-cached models return instantly).
async function startPrecache(node, opts) {
    if (node.civitai_precaching) return;
    const modelWidget = node.widgets?.find(w => w.name === opts.widgetName);
    const list = (modelWidget?.options?.values || []).filter(v => typeof v === "string" && v);
    if (!list.length) return;

    node.civitai_precaching = true;
    node.civitai_precacheBtn.name = "Pre-caching...";
    const wrap = node.civitai_precacheBarWrap;
    if (wrap) wrap.style.display = "block";

    const total = list.length;
    let done = 0;
    let idx = 0;
    const running = new Set();
    const errors = [];

    const updateBar = () => {
        const pct = total ? Math.round((done / total) * 100) : 100;
        if (node.civitai_precacheBarInner) node.civitai_precacheBarInner.style.width = pct + "%";
        if (node.civitai_precacheLabel) {
            const cur = [...running].join(", ");
            node.civitai_precacheLabel.textContent =
                `${pct}% (${done}/${total})` +
                (cur ? ` — fetching: ${cur}` : "") +
                (errors.length ? ` — errors: ${errors.join("; ")}` : "");
        }
    };
    updateBar();

    const worker = async () => {
        while (idx < list.length) {
            const name = list[idx++];
            running.add(name);
            updateBar();
            try {
                const resp = await fetch(opts.fetchUrl, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(withSource(node, { [opts.fetchBodyKey]: name, force: false })),
                });
                if (!resp.ok) {
                    errors.push(`${name}: HTTP ${resp.status}`);
                } else {
                    const data = await resp.json();
                    if (!data.success) errors.push(`${name}: ${data.error || "error"}`);
                }
            } catch (e) {
                errors.push(`${name}: ${e.message || e}`);
            } finally {
                running.delete(name);
                done++;
                updateBar();
            }
        }
    };

    await Promise.all([worker(), worker(), worker()]);

    node.civitai_precaching = false;
    node.civitai_precacheBtn.name = "Pre-cache all";
    updateBar();
    setFetchStatus(node, errors.length
        ? `Pre-cache done: ${done - errors.length}/${total} cached, ${errors.length} failed`
        : `Pre-cache done: ${total}/${total} cached`, { error: errors.length > 0 });
    setTimeout(() => { if (wrap) wrap.style.display = "none"; }, 8000);
}

// Shared fullscreen overlay (one per page): backdrop click or Escape closes it.
let _fsOverlay = null;
let _fsContent = null;
let _fsRerender = null;
let _fsNavigate = null;
let _fsNode = null;
let _fsMode = null; // "media" | "text"
// Last Kai node the user interacted with — its carousel owns the arrow/F/D/N keys
let _kaiActiveNode = null;

// One global capture-phase key hook (shared by both panels): when a Kai node is
// active, consume navigation keys before the workflow canvas can see them.
function _installKaiKeyHook() {
    if (typeof window === "undefined" || window._kaiKeyHookInstalled) return;
    window._kaiKeyHookInstalled = true;
    document.addEventListener("keydown", (e) => {
        const node = _kaiActiveNode;
        if (!node?.civitai_cache) return;
        const isArrow = e.key === "ArrowLeft" || e.key === "ArrowRight";
        const isClassNav = isArrow && e.altKey && e.shiftKey && !e.ctrlKey && !e.metaKey;
        const isModelNav = isArrow && e.altKey && !e.shiftKey && !e.ctrlKey && !e.metaKey;
        if (_fsOverlay && _fsOverlay.style.display === "flex") {
            // Fullscreen open: model/class switches still apply to the owner node
            // (fallback if the window-level fullscreen handler did not see the key)
            if ((isClassNav || isModelNav) && _fsNode) {
                e.preventDefault();
                e.stopPropagation();
                e.stopImmediatePropagation();
                if (isClassNav) navigateClassFilter(_fsNode, e.key === "ArrowLeft" ? -1 : 1);
                else navigateModelWidget(_fsNode, e.key === "ArrowLeft" ? -1 : 1);
                if (_fsRerender) _fsRerender();
            }
            return; // everything else belongs to the fullscreen handler
        }
        const t = e.target;
        if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
        const isFsKey = e.key === "f" || e.key === "F" || e.key === "d" || e.key === "D";
        const isN = e.key === "n" || e.key === "N";
        if (!isArrow && !isFsKey && !isN) return;
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();
        if (isClassNav) { navigateClassFilter(node, e.key === "ArrowLeft" ? -1 : 1); return; }
        if (isModelNav) { navigateModelWidget(node, e.key === "ArrowLeft" ? -1 : 1); return; }
        if (isArrow && (node.civitai_cache.images || []).length < 2) return;
        if (isArrow) navigateCarousel(node, e.key === "ArrowLeft" ? -1 : 1);
        else if (isN) {
            if (e.altKey && !e.ctrlKey && !e.metaKey) unblurCurrentImage(node);
            else if ((e.ctrlKey || e.metaKey) && e.altKey) toggleGlobalBlur(node);
        }
        else if (e.key === "f" || e.key === "F") node.civitai_previewFullBtn?.click();
        else node.civitai_descFullBtn?.click();
    }, true);
}

// Shared carousel navigation (minified arrows, keyboard, fullscreen arrows)
function navigateCarousel(node, dir) {
    const imgs = node.civitai_cache?.images || [];
    if (imgs.length < 2) return;
    node.civitai_image_index = ((node.civitai_image_index || 0) + dir + imgs.length) % imgs.length;
    updatePreviewContent(node);
}

// Re-align the node's derived state with the widget values restored from the
// workflow. The core restores widget values by direct assignment, without
// firing widget callbacks, so everything derived from a widget (class filter,
// metadata source, auto-fetch, last model) must be re-applied explicitly to
// keep the saved params and the node UI in sync.
function reapplySavedState(node, opts, attempt) {
    attempt = attempt || 0;
    if (!node.widgets?.length) {
        if (attempt < 8) setTimeout(() => reapplySavedState(node, opts, attempt + 1), 250);
        return;
    }
    const modelWidget = node.widgets.find(w => w.name === opts.widgetName);
    if (modelWidget) {
        hookModelWidgetValues(node, modelWidget);
        if (modelWidget.value && !node.civitai_lastModel) node.civitai_lastModel = modelWidget.value;
    }
    // Class filter: loadClassFilter re-reads the restored combo value and
    // re-applies it to the model list (class payload is memoized per source).
    const cw = node.civitai_classWidget || node.widgets.find(w => w.name === "class_filter");
    if (cw) loadClassFilter(node, opts);
    // Metadata source: the per-node combo (serialized in the workflow) wins
    // over the global localStorage default.
    const sw = node.widgets.find(w => w.name === "source");
    if (sw?.value) {
        const src = sw.value === SOURCES.huggingface ? "huggingface" : "civitai";
        if (src !== node.civitai_source) {
            node.civitai_source = src;
            try { localStorage.setItem(SOURCE_LS_KEY, src); } catch (e) { /* private mode */ }
        }
    }
    // Auto-fetch toggle
    const af = node.widgets.find(w => w.name === "auto-fetch on switch");
    if (af) node.civitai_autoFetch = !!af.value;
}

// Watch the model combo's values: on workflow reload the full model list is
// assigned asynchronously (after onConfigure), a plain assignment that would
// bypass applyClassFilter. Re-apply the active filter whenever a new list
// lands, and keep the unfiltered universe fresh while no filter is active.
function hookModelWidgetValues(node, modelWidget) {
    if (!modelWidget || modelWidget._kaiValuesHooked) return;
    try {
        modelWidget._kaiValuesHooked = true;
        const hookOptions = (options) => {
            if (!options || options._kaiValuesHooked) return;
            try {
                let current = options.values;
                Object.defineProperty(options, "_kaiValuesHooked", { value: true, configurable: true });
                Object.defineProperty(options, "values", {
                    configurable: true,
                    enumerable: true,
                    get() { return current; },
                    set(v) {
                        current = v;
                        onModelValuesSet(node, v);
                    },
                });
            } catch (e) { /* non-configurable options — filter just won't re-apply on list swap */ }
        };
        hookOptions(modelWidget.options);
        // If the frontend swaps the whole options object, hook the new one too
        let currentOptions = modelWidget.options;
        Object.defineProperty(modelWidget, "options", {
            configurable: true,
            get() { return currentOptions; },
            set(v) {
                currentOptions = v;
                hookOptions(v);
                onModelValuesSet(node, v?.values);
            },
        });
    } catch (e) { /* read-only widget — ignore */ }
}

function onModelValuesSet(node, values) {
    if (node.civitai_applyingFilter) return;
    const list = (values || []).filter(x => typeof x === "string" && x);
    if (!list.length) return;
    const f = node.civitai_classFilter;
    const known = node.civitai_allModelValues || [];
    if (!f || f === "All classes") {
        if (list.length >= known.length) node.civitai_allModelValues = list;
        return;
    }
    // A bigger list means the full list just arrived (workflow reload):
    // expand the universe before filtering so we never filter a truncated list
    if (list.length > known.length) node.civitai_allModelValues = list;
    applyClassFilter(node);
}

// Class filter: fetch per-file base model classes once per endpoint, fill the
// native combo, and filter the main model picker. "All classes" = default,
// unchanged behaviour.
async function loadClassFilter(node, opts) {
    const url = opts?.classesUrl;
    const cw = node.civitai_classWidget;
    if (!url || !cw) return;
    try {
        // Class lists come from the per-source disk cache: key the memo by source
        const cacheKey = `${url}::${getSource(node)}`;
        let payload = _typesCache[cacheKey];
        if (!payload) {
            const resp = await fetch(url, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(withSource(node, {})),
            });
            if (!resp.ok) return;
            payload = await resp.json();
            _typesCache[cacheKey] = payload;
        }
        const map = {};
        const bases = new Set();
        for (const f of payload.files || []) {
            const b = f.base || "unknown";
            map[f.name] = b;
            bases.add(b);
        }
        node.civitai_classMap = map;
        // Capture the unfiltered model list before any filter is applied
        const mw = node.widgets?.find(x => x.name === node.civitai_opts?.widgetName);
        if (mw?.options && (!node.civitai_classFilter || node.civitai_classFilter === "All classes")) {
            node.civitai_allModelValues = (mw.options.values || []).filter(x => typeof x === "string" && x);
        }
        const values = ["All classes", ...[...bases].sort()];
        cw.options.values = values;
        if (!values.includes(cw.value)) cw.value = "All classes";
        node.civitai_classFilter = cw.value;
        applyClassFilter(node);
    } catch (e) { /* filter is optional — ignore failures */ }
}

function applyClassFilter(node) {
    const w = node.widgets?.find(x => x.name === node.civitai_opts?.widgetName);
    if (!w?.options) return;
    // Full list = last known unfiltered values (kept fresh by the model callback)
    const current = (w.options.values || []).filter(v => typeof v === "string" && v);
    const all = (node.civitai_allModelValues?.length ? node.civitai_allModelValues : current);
    node.civitai_allModelValues = all;
    const f = node.civitai_classFilter;
    const map = node.civitai_classMap || {};
    const filtered = (f && f !== "All classes") ? all.filter(n => (map[n] || "unknown") === f) : all;
    // Guard the assignment: the hooked values setter must not re-enter applyClassFilter
    node.civitai_applyingFilter = true;
    try {
        w.options.values = filtered.length ? filtered : all;
    } finally {
        node.civitai_applyingFilter = false;
    }
    // If the current model no longer belongs to the selected class, auto-select
    // the first matching model (through the normal callback → panel auto-loads)
    const val = String(w.value ?? "");
    if (val && !w.options.values.includes(val)) {
        w.value = w.options.values[0];
        if (w.callback) w.callback.call(w, w.value);
    }
}

// Alt+Shift+Left/Right: cycle the class filter combo to the previous/next class
function navigateClassFilter(node, dir) {
    const cw = node.civitai_classWidget;
    const values = cw?.options?.values || [];
    if (values.length < 2) return;
    const cur = values.indexOf(cw.value);
    const next = values[((cur < 0 ? 0 : cur) + dir + values.length) % values.length];
    if (next === cw.value) return;
    cw.value = next;
    if (cw.callback) cw.callback.call(cw, next);
}

// Alt+Left/Right: switch the model dropdown to the previous/next entry
function navigateModelWidget(node, dir) {
    const opts = node.civitai_opts;
    const w = node.widgets?.find(w => w.name === opts?.widgetName);
    const list = (w?.options?.values || []).filter(v => typeof v === "string" && v);
    if (list.length < 2) return;
    const cur = list.indexOf(w.value);
    const next = list[((cur < 0 ? 0 : cur) + dir + list.length) % list.length];
    if (next === w.value) return;
    w.value = next;
    w.callback?.(next); // fires the wrapper: resets panel + auto cache/fetch
}

// N: toggle the blur on the current image only
function unblurCurrentImage(node) {
    const imgs = node.civitai_cache?.images || [];
    if (!imgs.length) return;
    const i = (node.civitai_image_index || 0) % imgs.length;
    node.civitai_nsfw_unblurred[i] = !node.civitai_nsfw_unblurred[i];
    updatePreviewContent(node);
}

// Ctrl+Alt+N: toggle the global NSFW blur switch; Alt+N: toggle current image.
// Returning to full blur also re-overlays every revealed image (full reset).
function toggleGlobalBlur(node) {
    node.civitai_nsfw_blur = node.civitai_nsfw_blur === false;
    if (node.civitai_nsfwBlurToggle) node.civitai_nsfwBlurToggle.checked = node.civitai_nsfw_blur;
    if (node.civitai_nsfw_blur) node.civitai_nsfw_unblurred = {};
    updatePreviewContent(node);
}

function _fsKeyHandler(e) {
    // Browser/OS essentials are never blocked
    if (e.key === "F5" || e.key === "F12") return;
    if (e.ctrlKey && ["r", "R", "t", "T", "w", "W"].includes(e.key)) return;

    const consume = () => {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();
    };

    if (e.key === "Escape") { consume(); closeFullscreen(); return; }

    // Alt+arrows in fullscreen behave exactly like in minified mode:
    // Alt+Shift+←/→ cycles the class filter, Alt+←/→ switches the model
    if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && e.altKey && _fsNode && !e.ctrlKey && !e.metaKey) {
        consume();
        if (e.shiftKey) navigateClassFilter(_fsNode, e.key === "ArrowLeft" ? -1 : 1);
        else navigateModelWidget(_fsNode, e.key === "ArrowLeft" ? -1 : 1);
        if (_fsRerender) _fsRerender();
        return;
    }

    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        // Never reach the workflow canvas while fullscreen is open (no focus drift)
        consume();
        if (_fsNavigate) _fsNavigate(e.key === "ArrowLeft" ? -1 : 1);
        else if (_fsMode === "text" && _fsContent) {
            // Text fullscreen: left/right scroll horizontal overflow
            _fsContent.scrollLeft += (e.key === "ArrowLeft" ? -1 : 1) * 80;
        }
        return;
    }

    const isN = e.key === "n" || e.key === "N";
    if (isN && _fsNode && !e.shiftKey) {
        consume();
        if (e.altKey && !e.ctrlKey && !e.metaKey) unblurCurrentImage(_fsNode);
        else if ((e.ctrlKey || e.metaKey) && e.altKey) toggleGlobalBlur(_fsNode);
        if (_fsRerender) _fsRerender();
        return;
    }

    // F / D while fullscreen is open: switch between image and description fullscreen
    const isF = e.key === "f" || e.key === "F";
    const isD = e.key === "d" || e.key === "D";
    if ((isF || isD) && _fsNode && !e.altKey && !e.ctrlKey && !e.metaKey) {
        consume();
        if (isF) _fsNode.civitai_previewFullBtn?.click();
        else _fsNode.civitai_descFullBtn?.click();
        return;
    }

    // Scroll keys keep their default behavior (scroll the focused fullscreen
    // content) but must not reach the main layout
    if (["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(e.key)) {
        e.stopPropagation();
        e.stopImmediatePropagation();
        return;
    }

    // Everything else is swallowed while fullscreen is open
    consume();
}

function closeFullscreen() {
    if (_fsOverlay) _fsOverlay.style.display = "none";
    if (_fsContent) _fsContent.innerHTML = "";
    _fsRerender = null;
    _fsNavigate = null;
    // Return focus to the owner's preview frame so arrow keys keep working right away
    const owner = _fsNode;
    _fsNode = null;
    _fsMode = null;
    window.removeEventListener("keydown", _fsKeyHandler, true);
    if (owner?.civitai_previewEl) owner.civitai_previewEl.focus();
}

function openFullscreen(buildContent, onRerender, onNavigate, ownerNode, mode) {
    _fsRerender = onRerender || null;
    _fsNavigate = onNavigate || null;
    _fsNode = ownerNode || null;
    _fsMode = mode || "media";
    if (!_fsOverlay) {
        _fsOverlay = document.createElement("div");
        _fsOverlay.style.cssText =
            "position:fixed;inset:0;background:rgba(0,0,0,0.92);z-index:99999;" +
            "display:none;align-items:center;justify-content:center;";
        _fsContent = document.createElement("div");
        _fsContent.tabIndex = -1; // focusable + scrollable so Up/Down scroll the text
        _fsContent.style.cssText = "max-width:95vw;max-height:92vh;overflow:auto;display:flex;align-items:center;justify-content:center;outline:none;";
        const closeBtn = document.createElement("div");
        closeBtn.textContent = "Close";
        closeBtn.style.cssText = "position:fixed;top:12px;right:16px;background:#2a2a2a;color:#eee;" +
            "border:1px solid #555;border-radius:3px;padding:4px 12px;font:13px sans-serif;cursor:pointer;";
        closeBtn.addEventListener("click", (e) => { e.stopPropagation(); closeFullscreen(); });
        const hint = document.createElement("div");
        hint.textContent = SHORTCUTS.map(sc => sc.keys + " " + sc.short).join(" · ");
        hint.style.cssText = "position:fixed;bottom:10px;left:50%;transform:translateX(-50%);" +
            "color:#aaa;font:11px sans-serif;background:rgba(0,0,0,0.5);padding:3px 10px;border-radius:3px;pointer-events:none;";
        _fsOverlay.tabIndex = -1; // focusable so arrow keys work immediately
        _fsOverlay.appendChild(_fsContent);
        _fsOverlay.appendChild(closeBtn);
        _fsOverlay.appendChild(hint);
        // No backdrop-click closing: only the Close button or Escape dismiss the
        // overlay, so clicking inside the content (e.g. selecting text) never closes it
        document.body.appendChild(_fsOverlay);
    }
    _fsContent.innerHTML = "";
    buildContent(_fsContent);
    _fsOverlay.style.display = "flex";
    // Capture phase so our handler runs before any workflow/canvas key handling
    // Window capture = earliest possible point, before any document-level handler
    window.addEventListener("keydown", _fsKeyHandler, true);
    // Freeze the canvas selection on the owner node while fullscreen is open
    if (ownerNode && app.canvas?.selectNode) {
        try { app.canvas.selectNode(ownerNode, false); } catch (err) { /* non-fatal */ }
    }
    // Focus last: selectNode triggers onNodeSelected, which must not steal it back
    _fsContent.focus(); // arrows up/down scroll the content, left/right navigate
}

// Dedicated hint for the exact phase where the full SHA256 of the model file
// runs (first time after a restart, or file modified). Localhost-only check.
async function hintIfHashing(node, opts, requestedModel, signal) {
    if (!opts.hashStatusUrl) return;
    try {
        const resp = await fetch(opts.hashStatusUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(withSource(node, { [opts.fetchBodyKey]: requestedModel })),
            signal,
        });
        if (resp.ok) {
            const h = await resp.json();
            if (!h.cached) setFetchStatus(node, "Hashing model file (one-time)...", { sticky: true });
        }
    } catch (e) { /* hint only — never block the flow */ }
}

// Cache-only auto display: peek the disk cache (localhost, no internet) and
// populate the panel if the selected model has a cache entry. On a miss the
// panel stays empty and the button keeps its "Fetch Civitai Info" label.
// Retries briefly because on page refresh the combo widget value is restored
// asynchronously (the model list loads via API after onConfigure).
async function autoLoadCache(node, opts, attempt) {
    attempt = attempt || 0;
    const modelWidget = node.widgets?.find(w => w.name === opts.widgetName);
    if (!modelWidget || !opts.peekUrl) {
        if (!modelWidget && attempt < 8) setTimeout(() => autoLoadCache(node, opts, attempt + 1), 250);
        return;
    }
    if (!modelWidget.value) {
        if (attempt < 8) setTimeout(() => autoLoadCache(node, opts, attempt + 1), 250);
        return;
    }
    const requestedModel = modelWidget.value;
    // Only the latest auto-load run may write the hint (load + configure + widget
    // callback can fire several runs concurrently)
    const token = (node.civitai_autoLoadToken = (node.civitai_autoLoadToken || 0) + 1);
    const stale = () => token !== node.civitai_autoLoadToken;
    // Hint that the node is auto-loading on its own (no internet involved)
    setFetchStatus(node, "Retrieving from cache...", { sticky: true });
    await hintIfHashing(node, opts, requestedModel);
    try {
        const resp = await fetch(opts.peekUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(withSource(node, { [opts.fetchBodyKey]: requestedModel })),
        });
        if (stale()) return;
        // 400/404 here just means "no usable cache entry" (e.g. widget value not
        // resolvable yet during workflow restore) — stay silent, it's automatic
        if (!resp.ok) { setFetchStatus(node, null); return; }
        const peek = await resp.json();
        if (stale()) return;
        if (!peek.exists || !peek.data) {
            setFetchStatus(node, `No cache — press Fetch to retrieve from ${sourceLabel(node)}`);
            return;
        }
        // Only display if the model is still the selected one
        if (node.widgets?.find(w => w.name === opts.widgetName)?.value !== requestedModel) {
            setFetchStatus(node, null);
            return;
        }
        node.civitai_cache = peek.data;
        node.civitai_image_index = 0;
        node.civitai_nsfw_unblurred = {};
        setFetchStatus(node, "Loaded from cache");
        updateButtonLabel(node);
        updatePreviewContent(node);
    } catch (e) {
        // Peek failed (e.g. server hiccup): stay silent, leave the "Fetch..." button as-is
        if (!stale()) setFetchStatus(node, null);
    }
}

async function doFetch(node, force, opts) {
    const modelWidget = node.widgets.find(w => w.name === opts.widgetName);
    if (!modelWidget?.value) return;
    const requestedModel = modelWidget.value;

    // Parallel fetches are allowed: every model gets its own request and none
    // aborts another. The backend dedups per file hash and always writes the
    // disk cache, so background fetches still get cached.
    const controller = new AbortController();
    (node.civitai_abortControllers ||= new Set()).add(controller);

    node.civitai_loadingCount = (node.civitai_loadingCount || 0) + 1;
    if (node.civitai_loadingCount === 1) updateButtonLabel(node, "Loading...");

    // Only touch the panel if the fetched model is still the selected one
    const isCurrent = () =>
        node.widgets.find(w => w.name === opts.widgetName)?.value === requestedModel;

    const postJson = (url, payload) => fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
    });

    try {
        // Phase 1 (non-forced only): disk cache via localhost peek — no internet needed
        if (!force && opts.peekUrl) {
            setFetchStatus(node, "Retrieving from cache...", { sticky: true });
            await hintIfHashing(node, opts, requestedModel, controller.signal);
            const peekStart = Date.now();
            const peekResp = await postJson(opts.peekUrl, withSource(node, { [opts.fetchBodyKey]: requestedModel }));
            if (peekResp.ok) {
                const peek = await peekResp.json();
                if (peek.exists && peek.data) {
                    if (isCurrent()) {
                        node.civitai_cache = peek.data;
                        node.civitai_image_index = 0;
                        node.civitai_nsfw_unblurred = {};
                        setFetchStatus(node, "Loaded from cache");
                        updateButtonLabel(node);
                        updatePreviewContent(node);
                    }
                    return;
                }
            }
            // Cache miss: keep the "Retrieving..." hint perceivable before switching
            const elapsed = Date.now() - peekStart;
            if (elapsed < 400) await new Promise(r => setTimeout(r, 400 - elapsed));
        }

        // Phase 2: real internet call to the selected source
        setFetchStatus(node, `Fetching from ${sourceLabel(node).toLowerCase()}...`, { sticky: true });
        const resp = await postJson(opts.fetchUrl, withSource(node, { [opts.fetchBodyKey]: requestedModel, force }));

        if (!resp.ok) {
            const errText = await resp.text();
            console.error(`[KaiCivitaiLoRA] HTTP ${resp.status}: ${errText}`);
            if (isCurrent()) setFetchStatus(node, `Fetch failed (HTTP ${resp.status})`, { error: true });
            return;
        }

        const data = await resp.json();

        if (isCurrent()) {
            if (!data.success) {
                console.log(`[KaiCivitaiLoRA] API: ${data.error || "unknown"}`);
                node.civitai_cache = data.data || null;
                setFetchStatus(node, `Fetch failed: ${data.error || "unknown error"}`, { error: true });
            } else {
                node.civitai_cache = data.data;
                node.civitai_image_index = 0;
                node.civitai_nsfw_unblurred = {};
                setFetchStatus(node, data.cached ? "Loaded from cache" : `Fetched from ${sourceLabel(node)}`);
            }
            updateButtonLabel(node);
            updatePreviewContent(node);
        } else if (!data.success) {
            console.log(`[KaiCivitaiLoRA] API (background, model switched): ${data.error || "unknown"}`);
        }
    } catch (e) {
        if (e.name !== "AbortError") {
            console.error(`[KaiCivitaiLoRA] Fetch failed:`, e);
            // fetch() throws TypeError on network-level failures (offline, DNS, CORS)
            const offline = e instanceof TypeError;
            if (isCurrent()) {
                setFetchStatus(node, offline
                    ? `Internet connection down — cannot reach ${sourceLabel(node)}`
                    : `Fetch failed: ${e.message || e}`, { error: true });
            }
        }
    } finally {
        node.civitai_abortControllers?.delete(controller);
        node.civitai_loadingCount = Math.max(0, (node.civitai_loadingCount || 1) - 1);
        if (node.civitai_loadingCount === 0) {
            updateButtonLabel(node);
            // Clear a sticky phase hint only if no outcome message replaced it
            const t = node.civitai_statusEl?.textContent || "";
            if (t.startsWith("Fetching") || t.startsWith("Retrieving")) setFetchStatus(node, null);
        }
    }
}

async function doClear(node, opts) {
    const modelWidget = node.widgets.find(w => w.name === opts.widgetName);
    if (!modelWidget?.value || !opts.clearUrl) return;
    const requestedModel = modelWidget.value;
    try {
        const resp = await fetch(opts.clearUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(withSource(node, { [opts.fetchBodyKey]: requestedModel })),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok || !data.success) {
            setFetchStatus(node, `Clear failed: ${data.error || `HTTP ${resp.status}`}`, { error: true });
            return;
        }
        // Reset the panel only if the cleared model is still the selected one
        if (node.widgets.find(w => w.name === opts.widgetName)?.value === requestedModel) {
            node.civitai_cache = null;
            node.civitai_image_index = 0;
            node.civitai_nsfw_unblurred = {};
            updateButtonLabel(node);
            updatePreviewContent(node);
        }
        setFetchStatus(node, data.cleared ? "Cache cleared" : "No cache entry for this model");
    } catch (e) {
        setFetchStatus(node, `Clear failed: ${e.message || e}`, { error: true });
    }
}

async function doClearOrphans(node, opts) {
    if (!opts.orphansUrl) return;
    setFetchStatus(node, "Scanning models and cache for orphans...", { sticky: true });
    try {
        const resp = await fetch(opts.orphansUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({}),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok || !data.success) {
            // 405 = the running server has no POST route for this path (ComfyUI's
            // static catch-all answers 405 instead of 404): backend is stale.
            const hint = resp.status === 405 ? " — route not registered on the running server, restart ComfyUI (a UI reload is not enough)" : "";
            setFetchStatus(node, `Clear orphans failed: ${data.error || `HTTP ${resp.status}`}${hint}`, { error: true });
            return;
        }
        const parts = Object.entries(data.removed || {}).map(([s, n]) => `${s}: ${n}`);
        const total = Object.values(data.removed || {}).reduce((a, b) => a + b, 0);
        setFetchStatus(node, total || data.hashes_pruned
            ? `Orphan cache cleared — ${parts.join(", ")}, hashes.json: ${data.hashes_pruned ?? 0} pruned (${data.valid_hashes ?? 0} existing models scanned)`
            : `No orphans found (${data.valid_hashes ?? 0} existing models scanned)`);
    } catch (e) {
        setFetchStatus(node, `Clear orphans failed: ${e.message || e}`, { error: true });
    }
}

function updateButtonLabel(node, override) {
    if (override) { node.civitai_button.name = override; return; }
    node.civitai_button.name = node.civitai_cache ? "Refresh" : `Fetch ${sourceLabel(node)} Info`;
}

// Show a transient hint in the panel. Sticky messages (the "Fetching..." one)
// stay until replaced; others auto-hide after a few seconds.
function setFetchStatus(node, text, opts) {
    const el = node.civitai_statusEl;
    if (!el) return;
    if (node.civitai_statusTimer) { clearTimeout(node.civitai_statusTimer); node.civitai_statusTimer = null; }
    if (!text) { el.style.display = "none"; el.textContent = ""; return; }
    el.textContent = text;
    el.style.color = opts?.error ? "#ff6b6b" : "#9cdcfe";
    el.style.display = "block";
    if (!opts?.sticky) {
        node.civitai_statusTimer = setTimeout(() => {
            el.style.display = "none";
            el.textContent = "";
            node.civitai_statusTimer = null;
        }, 6000);
    }
}

function updatePreviewContent(node) {
    const c = node.civitai_cache;
    const { civitai_modelEl:modelEl, civitai_modelLinkEl:modelLink, civitai_triggersHeaderEl:trigHeader, civitai_copyAllBtnEl:copyAllBtn,
            civitai_triggersEl:trig, civitai_descLabelEl:descLabel,
            civitai_descEl:descEl, civitai_jsonLabelEl:jsonLabel,
            civitai_jsonEl:jsonEl, civitai_previewEl:preview,
            civitai_previewImg:imgEl, civitai_previewNsfw:nsfw, civitai_nsfwDot:nsfwDot,
            civitai_classTag:classTag,
            civitai_nsfwBar:nsfwBar, civitai_nsfwBlurToggle:blurToggle,
            civitai_nsfwReset:resetLink,
            civitai_previewPagination:pag, civitai_previewArrowL:al,
            civitai_previewArrowR:ar, civitai_previewFullBtn:previewFullBtn } = node;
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

    // Page link from the cached modelId, on the source the entry came from
    if (c?.modelId) {
        const src = c.source === "huggingface" ? "huggingface" : "civitai";
        modelLink.href = src === "huggingface"
            ? `https://huggingface.co/${c.modelId}`
            : `https://civitai.com/models/${c.modelId}`;
        modelLink.textContent = src === "huggingface" ? "View on HuggingFace" : "View on Civitai";
        modelLink.style.display = "inline-block";
    } else {
        modelLink.style.display = "none";
        modelLink.removeAttribute("href");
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
        descLabel.style.display = "flex";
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

    if (!c) { preview.style.display = "none"; if (nsfwBar) nsfwBar.style.display = "none"; if (modelLink) modelLink.style.display = "none"; if (previewFullBtn) previewFullBtn.style.display = "none"; if (nsfwDot) nsfwDot.style.display = "none"; if (classTag) classTag.style.display = "none"; return; }

    const images = c.images || [];
    if (!images.length) { preview.style.display = "none"; if (nsfwBar) nsfwBar.style.display = "none"; if (previewFullBtn) previewFullBtn.style.display = "none"; if (nsfwDot) nsfwDot.style.display = "none"; if (classTag) classTag.style.display = "none"; return; }

    preview.style.display = "flex";
    if (previewFullBtn) previewFullBtn.style.display = "flex";
    nsfwBar.style.display = "flex";
    blurToggle.checked = node.civitai_nsfw_blur !== false;

    // Disable the blur switch and reset link when no image in the carousel is NSFW
    const hasNsfw = images.some(im => im?.nsfw);
    blurToggle.disabled = !hasNsfw;
    if (resetLink) {
        resetLink.style.pointerEvents = hasNsfw ? "auto" : "none";
        resetLink.style.color = hasNsfw ? "#6cb6ff" : "#555";
        resetLink.style.textDecoration = hasNsfw ? "underline" : "none";
    }
    const idx = node.civitai_image_index || 0;
    const i = idx % images.length;
    const info = images[i];
    if (!info) return;

    pag.textContent = `${i + 1} / ${images.length}`;
    al.style.display = images.length > 1 ? "flex" : "none";
    ar.style.display = images.length > 1 ? "flex" : "none";

    const imgIdx = images.findIndex(im => im.url === info.url);
    if (imgIdx < 0) return;
    const mediaUrl = `/kai/${c && c.source ? c.source : getSource(node)}/image/${c.hash}/${imgIdx}`;
    const vid = node.civitai_previewVideo;
    // Real NSFW blur: the media element itself is blurred until the user clicks to reveal
    // (scale hides the transparent edges the blur leaves around the image)
    const nsfwHidden = !!(node.civitai_nsfw_blur !== false && info.nsfw && !node.civitai_nsfw_unblurred[i]);
    const blur = nsfwHidden ? "blur(20px) saturate(0.5)" : "";
    const blurScale = nsfwHidden ? "scale(1.1)" : "";
    if (info.type === "video" || _isVideoUrl(info.url || "")) {
        imgEl.style.display = "none";
        imgEl.style.filter = "";
        imgEl.style.transform = "";
        vid.controls = true;
        // Autoplay like the fullscreen view (muted so browsers allow it)
        vid.muted = true;
        vid.autoplay = true;
        vid.loop = true;
        vid.playsInline = true;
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
    // Red "N" square marks NSFW-classified images, shown even after reveal
    if (nsfwDot) nsfwDot.style.display = info.nsfw ? "block" : "none";
    // Blue base-class tag on the upper-left, next to the N tag when present.
    // Shows "baseModel - model name", the name in a lighter font weight.
    if (classTag) {
        if (c.baseModel) {
            classTag.style.display = "block";
            classTag.style.left = info.nsfw ? "22px" : "4px";
            classTag.innerHTML = "";
            classTag.appendChild(document.createTextNode(c.baseModel));
            if (c.modelName || c.name) {
                const sep = document.createElement("span");
                sep.textContent = " - ";
                sep.style.cssText = "font-weight:normal;opacity:0.85;";
                const nm = document.createElement("span");
                nm.textContent = c.modelName || c.name;
                nm.style.cssText = "font-weight:normal;color:rgba(255,255,255,0.75);";
                classTag.appendChild(sep);
                classTag.appendChild(nm);
            }
        } else {
            classTag.style.display = "none";
        }
    }

    // Keep this node's fullscreen overlay in sync with panel updates
    // (e.g. after a model/class switch via keyboard)
    if (_fsOverlay && _fsOverlay.style.display === "flex" && _fsNode === node && _fsRerender) _fsRerender();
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
    const mediaUrl = `/kai/${c && c.source ? c.source : getSource(node)}/image/${c.hash}/${imgIdx}`;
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
