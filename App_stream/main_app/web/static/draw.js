/**
 * Draw Module – polygon & rectangle drawing on the video canvas overlay.
 * 
 * MODES:
 *   "polygon"  – click to add vertices, double-click or click first vertex to close
 *   "rect"     – click-drag to draw a rectangle (auto-converted to 4 polygon vertices)
 * 
 * After drawing, the user clicks "Lưu" to send the polygon to the server via SocketIO.
 */

(function () {
    /* ───── DOM refs ───── */
    const canvas = document.getElementById("draw-canvas");
    const ctx = canvas.getContext("2d");
    const videoContainer = document.getElementById("video-container");
    const videoStream = document.getElementById("video-stream");

    const btnPolygon = document.getElementById("btn-draw-polygon");
    const btnRect = document.getElementById("btn-draw-rect");
    const btnUndo = document.getElementById("btn-draw-undo");
    const btnClear = document.getElementById("btn-draw-clear");
    const btnSave = document.getElementById("btn-draw-save");
    const btnCancel = document.getElementById("btn-draw-cancel");

    const modeIndicator = document.getElementById("draw-mode-indicator");
    const modeText = document.getElementById("draw-mode-text");
    const modeHint = document.getElementById("draw-mode-hint");

    /* ───── State ───── */
    let mode = null;              // null | "polygon" | "rect"
    let points = [];              // finished polygon points [{x,y}, ...]
    let tempPoint = null;         // mouse follower in polygon mode
    let rectStart = null;         // rect drag start
    let rectEnd = null;           // rect drag end
    let isDragging = false;
    let videoNatW = 1280;         // natural/stream resolution
    let videoNatH = 720;
    let savedPolygon = null;      // currently saved polygon (normalised 0-1)

    /* ───── Constants ───── */
    const CLOSE_RADIUS = 12;      // px – click within this to close polygon
    const VERTEX_RADIUS = 5;
    const COLORS = {
        fill: "rgba(59, 130, 246, 0.15)",
        stroke: "#3b82f6",
        vertex: "#60a5fa",
        vertexStroke: "#1e3a5f",
        preview: "rgba(59, 130, 246, 0.35)",
        saved: "rgba(34, 197, 94, 0.12)",
        savedStroke: "#22c55e",
    };

    /* ───── Canvas sizing ───── */
    function resizeCanvas() {
        const rect = videoContainer.getBoundingClientRect();
        canvas.width = rect.width;
        canvas.height = rect.height;
        render();
    }

    new ResizeObserver(resizeCanvas).observe(videoContainer);
    window.addEventListener("resize", resizeCanvas);
    resizeCanvas();

    /* ───── Coordinate helpers ───── */
    // Convert mouse event → canvas-local coords
    function canvasCoords(e) {
        const r = canvas.getBoundingClientRect();
        return { x: e.clientX - r.left, y: e.clientY - r.top };
    }

    // Canvas px → normalised 0-1 (relative to video display area)
    function toNorm(p) {
        const va = videoArea();
        return {
            x: (p.x - va.x) / va.w,
            y: (p.y - va.y) / va.h,
        };
    }

    // Normalised 0-1 → canvas px
    function fromNorm(p) {
        const va = videoArea();
        return {
            x: va.x + p.x * va.w,
            y: va.y + p.y * va.h,
        };
    }

    // Normalised 0-1 → pixel coords (for the actual stream resolution)
    function toPixel(p) {
        return [Math.round(p.x * videoNatW), Math.round(p.y * videoNatH)];
    }

    // The actual display area of the video within the container (object-fit:contain)
    function videoArea() {
        const cw = canvas.width, ch = canvas.height;
        const vr = videoNatW / videoNatH;
        const cr = cw / ch;
        let w, h, x, y;
        if (cr > vr) {
            h = ch; w = ch * vr;
            x = (cw - w) / 2; y = 0;
        } else {
            w = cw; h = cw / vr;
            x = 0; y = (ch - h) / 2;
        }
        return { x, y, w, h };
    }

    /* ───── Render ───── */
    function render() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // Draw saved polygon (green, behind active drawing)
        if (savedPolygon && savedPolygon.length >= 3 && mode === null && points.length === 0) {
            drawPolygon(savedPolygon.map(fromNorm), COLORS.saved, COLORS.savedStroke, false);
        }

        if (mode === "polygon") {
            renderPolygonMode();
        } else if (mode === "rect") {
            renderRectMode();
        } else if (points.length >= 3) {
            // Finished shape, not in drawing mode
            drawPolygon(points, COLORS.fill, COLORS.stroke, true);
        }
    }

    function renderPolygonMode() {
        if (points.length === 0 && !tempPoint) return;

        ctx.beginPath();
        ctx.moveTo(points[0]?.x ?? tempPoint.x, points[0]?.y ?? tempPoint.y);
        for (let i = 1; i < points.length; i++) {
            ctx.lineTo(points[i].x, points[i].y);
        }
        if (tempPoint && points.length > 0) {
            ctx.lineTo(tempPoint.x, tempPoint.y);
        }
        // stroke preview line back to start
        if (points.length >= 2 && tempPoint) {
            ctx.strokeStyle = COLORS.preview;
            ctx.setLineDash([6, 4]);
            ctx.lineWidth = 1.5;
            ctx.stroke();

            // dashed line from tempPoint back to first point
            ctx.beginPath();
            ctx.moveTo(tempPoint.x, tempPoint.y);
            ctx.lineTo(points[0].x, points[0].y);
            ctx.stroke();
            ctx.setLineDash([]);
        }

        // solid line for confirmed segments
        if (points.length >= 2) {
            ctx.beginPath();
            ctx.moveTo(points[0].x, points[0].y);
            for (let i = 1; i < points.length; i++) {
                ctx.lineTo(points[i].x, points[i].y);
            }
            ctx.strokeStyle = COLORS.stroke;
            ctx.lineWidth = 2;
            ctx.setLineDash([]);
            ctx.stroke();
        }

        // current segment (last confirmed → mouse)
        if (tempPoint && points.length > 0) {
            ctx.beginPath();
            ctx.moveTo(points[points.length - 1].x, points[points.length - 1].y);
            ctx.lineTo(tempPoint.x, tempPoint.y);
            ctx.strokeStyle = COLORS.stroke;
            ctx.lineWidth = 2;
            ctx.setLineDash([4, 4]);
            ctx.stroke();
            ctx.setLineDash([]);
        }

        // vertices
        points.forEach((p, i) => {
            ctx.beginPath();
            ctx.arc(p.x, p.y, VERTEX_RADIUS, 0, Math.PI * 2);
            ctx.fillStyle = i === 0 && points.length >= 3 ? "#22c55e" : COLORS.vertex;
            ctx.fill();
            ctx.strokeStyle = COLORS.vertexStroke;
            ctx.lineWidth = 2;
            ctx.stroke();
        });

        // close-zone highlight on first vertex
        if (points.length >= 3 && tempPoint) {
            const d = dist(tempPoint, points[0]);
            if (d < CLOSE_RADIUS) {
                ctx.beginPath();
                ctx.arc(points[0].x, points[0].y, CLOSE_RADIUS, 0, Math.PI * 2);
                ctx.fillStyle = "rgba(34, 197, 94, 0.25)";
                ctx.fill();
            }
        }
    }

    function renderRectMode() {
        if (!rectStart) return;
        const end = rectEnd || rectStart;
        const x = Math.min(rectStart.x, end.x);
        const y = Math.min(rectStart.y, end.y);
        const w = Math.abs(end.x - rectStart.x);
        const h = Math.abs(end.y - rectStart.y);

        ctx.fillStyle = COLORS.fill;
        ctx.fillRect(x, y, w, h);

        ctx.strokeStyle = COLORS.stroke;
        ctx.lineWidth = 2;
        ctx.setLineDash(isDragging ? [6, 4] : []);
        ctx.strokeRect(x, y, w, h);
        ctx.setLineDash([]);

        // corner vertices
        const corners = [
            { x, y }, { x: x + w, y },
            { x, y: y + h }, { x: x + w, y: y + h },
        ];
        corners.forEach((c) => {
            ctx.beginPath();
            ctx.arc(c.x, c.y, VERTEX_RADIUS, 0, Math.PI * 2);
            ctx.fillStyle = COLORS.vertex;
            ctx.fill();
            ctx.strokeStyle = COLORS.vertexStroke;
            ctx.lineWidth = 2;
            ctx.stroke();
        });

        // size label
        if (w > 30 && h > 20) {
            const va = videoArea();
            const pw = Math.round((w / va.w) * videoNatW);
            const ph = Math.round((h / va.h) * videoNatH);
            const label = `${pw} × ${ph}`;
            ctx.font = "12px Inter, system-ui, sans-serif";
            ctx.fillStyle = "rgba(0,0,0,0.6)";
            const tm = ctx.measureText(label);
            const lx = x + w / 2 - tm.width / 2 - 4;
            const ly = y + h / 2 - 10;
            ctx.fillRect(lx, ly, tm.width + 8, 20);
            ctx.fillStyle = "#e8ecf4";
            ctx.fillText(label, lx + 4, ly + 14);
        }
    }

    function drawPolygon(pts, fill, stroke, showVertices) {
        if (pts.length < 3) return;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 2;
        ctx.stroke();

        if (showVertices) {
            pts.forEach((p) => {
                ctx.beginPath();
                ctx.arc(p.x, p.y, VERTEX_RADIUS, 0, Math.PI * 2);
                ctx.fillStyle = COLORS.vertex;
                ctx.fill();
                ctx.strokeStyle = COLORS.vertexStroke;
                ctx.lineWidth = 2;
                ctx.stroke();
            });
        }
    }

    /* ───── Mode switching ───── */
    function setMode(newMode) {
        // toggle off
        if (mode === newMode) {
            exitMode();
            return;
        }
        exitMode();
        mode = newMode;

        btnPolygon.classList.toggle("active", mode === "polygon");
        btnRect.classList.toggle("active", mode === "rect");
        btnCancel.style.display = mode ? "" : "none";

        canvas.style.pointerEvents = mode ? "auto" : "none";
        canvas.style.cursor = mode === "polygon" ? "crosshair" : (mode === "rect" ? "crosshair" : "default");

        modeIndicator.classList.toggle("hidden", !mode);
        if (mode === "polygon") {
            modeText.textContent = "🔷 Chế độ vẽ Polygon";
            modeHint.textContent = "Click để thêm điểm • Double-click hoặc click điểm đầu để đóng";
        } else if (mode === "rect") {
            modeText.textContent = "🟦 Chế độ vẽ Rectangle";
            modeHint.textContent = "Kéo chuột để vẽ hình chữ nhật";
        }

        render();
    }

    function exitMode() {
        mode = null;
        tempPoint = null;
        rectStart = null;
        rectEnd = null;
        isDragging = false;

        btnPolygon.classList.remove("active");
        btnRect.classList.remove("active");
        btnCancel.style.display = "none";
        modeIndicator.classList.add("hidden");

        canvas.style.pointerEvents = points.length > 0 ? "none" : "none";
        canvas.style.cursor = "default";

        render();
    }

    function finishShape() {
        exitMode();
        updateButtons();
        render();
    }

    /* ───── Event handlers ───── */
    canvas.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        const p = canvasCoords(e);

        if (mode === "polygon") {
            // close polygon if clicking near first vertex
            if (points.length >= 3) {
                const d = dist(p, points[0]);
                if (d < CLOSE_RADIUS) {
                    finishShape();
                    return;
                }
            }
            points.push(p);
            updateButtons();
            render();
        } else if (mode === "rect") {
            points = [];
            rectStart = p;
            rectEnd = p;
            isDragging = true;
            render();
        }
    });

    canvas.addEventListener("mousemove", (e) => {
        const p = canvasCoords(e);
        if (mode === "polygon") {
            tempPoint = p;
            render();
        } else if (mode === "rect" && isDragging) {
            rectEnd = p;
            render();
        }
    });

    canvas.addEventListener("mouseup", (e) => {
        if (mode === "rect" && isDragging) {
            isDragging = false;
            const p = canvasCoords(e);
            rectEnd = p;
            // convert rect to 4-point polygon
            const x1 = Math.min(rectStart.x, rectEnd.x);
            const y1 = Math.min(rectStart.y, rectEnd.y);
            const x2 = Math.max(rectStart.x, rectEnd.x);
            const y2 = Math.max(rectStart.y, rectEnd.y);
            if (x2 - x1 > 5 && y2 - y1 > 5) {
                points = [
                    { x: x1, y: y1 },
                    { x: x2, y: y1 },
                    { x: x2, y: y2 },
                    { x: x1, y: y2 },
                ];
                rectStart = null;
                rectEnd = null;
                finishShape();
            }
        }
    });

    canvas.addEventListener("dblclick", (e) => {
        if (mode === "polygon" && points.length >= 3) {
            // remove the last point added by the second click of dblclick
            points.pop();
            finishShape();
        }
    });

    // right-click to cancel
    canvas.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        if (mode) {
            exitMode();
            points = [];
            updateButtons();
            render();
        }
    });

    /* ───── Toolbar buttons ───── */
    btnPolygon.addEventListener("click", () => setMode("polygon"));
    btnRect.addEventListener("click", () => setMode("rect"));

    btnUndo.addEventListener("click", () => {
        if (mode === "polygon" && points.length > 0) {
            points.pop();
            updateButtons();
            render();
        } else if (!mode && points.length > 0) {
            points = [];
            updateButtons();
            render();
        }
    });

    btnClear.addEventListener("click", () => {
        points = [];
        rectStart = null;
        rectEnd = null;
        tempPoint = null;
        exitMode();
        updateButtons();
        render();
    });

    btnCancel.addEventListener("click", () => {
        points = [];
        rectStart = null;
        rectEnd = null;
        tempPoint = null;
        exitMode();
        updateButtons();
        render();
    });

    btnSave.addEventListener("click", () => {
        if (points.length < 3) return;

        // Convert canvas points → normalised, then to pixel coords
        const normPts = points.map(toNorm);
        const pixelPts = normPts.map(toPixel);

        // Save via socket
        socket.emit("save_polygon", { polygon: pixelPts });

        savedPolygon = normPts;
        showToast("✅ Vùng phát hiện đã được lưu!", "success");

        // Clear active drawing
        points = [];
        exitMode();
        updateButtons();
        render();
    });

    function updateButtons() {
        const hasPoints = points.length > 0;
        const hasShape = points.length >= 3;
        btnUndo.disabled = !hasPoints;
        btnClear.disabled = !hasPoints;
        btnSave.disabled = !hasShape;
    }

    /* ───── Keyboard shortcuts ───── */
    document.addEventListener("keydown", (e) => {
        // Ctrl+Z → undo
        if (e.ctrlKey && e.key === "z") {
            e.preventDefault();
            btnUndo.click();
        }
        // Escape → cancel
        if (e.key === "Escape" && mode) {
            btnCancel.click();
        }
        // P → polygon mode
        if (e.key === "p" && !e.ctrlKey && !e.altKey && document.activeElement.tagName !== "INPUT") {
            btnPolygon.click();
        }
        // R → rect mode
        if (e.key === "r" && !e.ctrlKey && !e.altKey && document.activeElement.tagName !== "INPUT") {
            btnRect.click();
        }
    });

    /* ───── Helpers ───── */
    function dist(a, b) {
        return Math.hypot(a.x - b.x, a.y - b.y);
    }

    /* ───── Toast notifications ───── */
    function showToast(message, type) {
        const container = document.getElementById("toast-container");
        const toast = document.createElement("div");
        toast.className = `toast toast-${type || "info"}`;
        toast.textContent = message;
        container.appendChild(toast);
        requestAnimationFrame(() => toast.classList.add("show"));
        setTimeout(() => {
            toast.classList.remove("show");
            toast.addEventListener("transitionend", () => toast.remove());
        }, 3000);
    }

    /* ───── Load current polygon from server ───── */
    socket.on("polygon_data", (data) => {
        if (data && data.polygon && data.polygon.length >= 3) {
            // data.polygon = [[x,y], [x,y], ...] in pixels
            videoNatW = data.stream_size?.[0] || videoNatW;
            videoNatH = data.stream_size?.[1] || videoNatH;
            savedPolygon = data.polygon.map(([px, py]) => ({
                x: px / videoNatW,
                y: py / videoNatH,
            }));
            render();
        }
    });

    socket.on("polygon_saved", (data) => {
        if (data && data.success) {
            // already handled in btnSave click
        } else {
            showToast("❌ Lưu thất bại: " + (data?.error || "Unknown error"), "error");
        }
    });

    // Request current polygon on connect
    socket.on("connect", () => {
        socket.emit("get_polygon");
    });

    /* ───── Update video natural size when first frame arrives ───── */
    const origFrameHandler = socket._callbacks?.$frame;
    videoStream.addEventListener("load", function () {
        if (videoStream.naturalWidth > 0) {
            videoNatW = videoStream.naturalWidth;
            videoNatH = videoStream.naturalHeight;
        }
    });

    /* ───── Init ───── */
    updateButtons();
})();
