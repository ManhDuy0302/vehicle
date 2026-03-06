const socket = io();
const videoStream = document.getElementById("video-stream");
const videoOverlay = document.getElementById("video-overlay");
const historyList = document.getElementById("history-list");
const statusIndicator = document.getElementById("status-indicator");
const statusText = statusIndicator.querySelector(".status-text");
const totalCount = document.getElementById("total-count");
const carCount = document.getElementById("car-count");
const motoCount = document.getElementById("moto-count");
const truckCount = document.getElementById("truck-count");
const filterType = document.getElementById("filter-type");
const btnClear = document.getElementById("btn-clear");
const modalOverlay = document.getElementById("modal-overlay");
const modalImage = document.getElementById("modal-image");
const modalInfo = document.getElementById("modal-info");
const modalClose = document.getElementById("modal-close");

const CLASS_LABELS = { car: "Ô tô", motorbike: "Xe máy", truck: "Xe tải" };
let counts = { total: 0, car: 0, motorbike: 0, truck: 0 };
let hasSignal = false;

socket.on("connect", () => {
    statusIndicator.className = "status online";
    statusText.textContent = "Đang hoạt động";
});

socket.on("disconnect", () => {
    statusIndicator.className = "status offline";
    statusText.textContent = "Mất kết nối";
});

socket.on("frame", (data) => {
    if (!hasSignal) {
        hasSignal = true;
        videoOverlay.classList.add("hidden");
    }
    videoStream.src = "data:image/jpeg;base64," + data.image;
});

socket.on("detection", (entry) => {
    addHistoryCard(entry);
    counts.total++;
    if (entry.class_name in counts) counts[entry.class_name]++;
    updateStats();
});

function addHistoryCard(entry) {
    if (historyList.querySelector(".empty-state")) {
        historyList.innerHTML = "";
    }

    const card = document.createElement("div");
    card.className = "history-card";
    card.dataset.type = entry.class_name;
    card.dataset.entry = JSON.stringify(entry);

    const currentFilter = filterType.value;
    if (currentFilter !== "all" && entry.class_name !== currentFilter) {
        card.classList.add("hidden");
    }

    const thumbSrc = entry.thumb ? "data:image/jpeg;base64," + entry.thumb : "";
    const plateDisplay = entry.plate || "Chưa nhận diện";
    const plateClass = entry.plate ? "" : " empty";
    const badgeClass = "badge-" + entry.class_name;
    const classLabel = CLASS_LABELS[entry.class_name] || entry.class_name;
    const brandDisplay = entry.brand ? ` <span class="card-brand">• ${entry.brand}</span>` : "";

    card.innerHTML =
        `<img class="card-thumb" src="${thumbSrc}" alt="Vehicle">` +
        `<div class="card-info">` +
        `<div class="card-plate${plateClass}">${plateDisplay}</div>` +
        `<div class="card-row">` +
        `<span class="card-badge ${badgeClass}">${classLabel}</span>` +
        brandDisplay +
        `</div>` +
        `<div class="card-time">${entry.time} - ${entry.date}</div>` +
        `</div>`;

    card.addEventListener("click", () => openModal(entry));
    historyList.prepend(card);

    while (historyList.children.length > 200) {
        historyList.removeChild(historyList.lastChild);
    }
}

function updateStats() {
    totalCount.textContent = counts.total;
    carCount.textContent = counts.car;
    motoCount.textContent = counts.motorbike;
    truckCount.textContent = counts.truck;
}

function openModal(entry) {
    const thumbSrc = entry.thumb ? "data:image/jpeg;base64," + entry.thumb : "";
    modalImage.src = thumbSrc;

    const classLabel = CLASS_LABELS[entry.class_name] || entry.class_name;
    const fields = [
        ["Loại phương tiện", classLabel],
        ["Biển số", entry.plate || "---"],
        ["Hãng xe", entry.brand || "---"],
        ["Độ tin cậy", entry.conf + "%"],
        ["Thời gian", entry.time + " - " + entry.date],
    ];

    modalInfo.innerHTML = fields.map(([label, value]) =>
        `<div class="modal-field">` +
        `<span class="modal-label">${label}</span>` +
        `<span class="modal-value">${value}</span>` +
        `</div>`
    ).join("");

    modalOverlay.classList.remove("hidden");
}

modalClose.addEventListener("click", () => modalOverlay.classList.add("hidden"));
modalOverlay.addEventListener("click", (e) => {
    if (e.target === modalOverlay) modalOverlay.classList.add("hidden");
});

filterType.addEventListener("change", () => {
    const val = filterType.value;
    document.querySelectorAll(".history-card").forEach((card) => {
        if (val === "all" || card.dataset.type === val) {
            card.classList.remove("hidden");
        } else {
            card.classList.add("hidden");
        }
    });
});

btnClear.addEventListener("click", () => {
    historyList.innerHTML = "";
    counts = { total: 0, car: 0, motorbike: 0, truck: 0 };
    updateStats();
    showEmptyState();
});

function showEmptyState() {
    historyList.innerHTML =
        `<div class="empty-state">` +
        `<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">` +
        `<rect x="3" y="3" width="18" height="18" rx="2"/>` +
        `<line x1="9" y1="9" x2="15" y2="15"/>` +
        `<line x1="15" y1="9" x2="9" y2="15"/>` +
        `</svg>` +
        `<span>Chưa có phương tiện nào được phát hiện</span>` +
        `</div>`;
}

showEmptyState();
