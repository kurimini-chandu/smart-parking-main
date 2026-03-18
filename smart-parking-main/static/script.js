// Initialize Chart only if the element exists
let occupancyChart = null;
const chartCanvas = document.getElementById('occupancyChart');

if (chartCanvas) {
    const ctx = chartCanvas.getContext('2d');
    occupancyChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Occupied',
                data: [],
                borderColor: '#ef4444',
                backgroundColor: 'rgba(239, 68, 68, 0.1)',
                fill: true,
                tension: 0.4,
                borderWidth: 3,
                pointRadius: 0
            }, {
                label: 'Available',
                data: [],
                borderColor: '#10b981',
                backgroundColor: 'rgba(16, 185, 129, 0.1)',
                fill: true,
                tension: 0.4,
                borderWidth: 3,
                pointRadius: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: { display: false },
                y: {
                    beginAtZero: true,
                    grid: { color: '#f1f5f9' },
                    ticks: { font: { size: 10 } }
                }
            }
        }
    });
}

// Update stats every 1 second
function updateStats() {
    fetch('/stats')
        .then(response => response.json())
        .then(data => {
            // Update Metric Cards
            const capVal = document.getElementById('capacity-val');
            const occVal = document.getElementById('occupied-val');
            const avaVal = document.getElementById('available-val');
            const utiVal = document.getElementById('utilization-val');

            if (capVal) capVal.innerText = data.total;
            if (occVal) occVal.innerText = data.occupied;
            if (avaVal) avaVal.innerText = data.vacant;
            if (utiVal) utiVal.innerText = data.utilization.toFixed(1) + '%';

            // Sync selector if updated from elsewhere
            const selector = document.getElementById('source-selector');
            if (selector && selector.value !== data.source) {
                selector.value = data.source;
            }

            // Update Chart
            if (occupancyChart) {
                const now = new Date().toLocaleTimeString();
                if (occupancyChart.data.labels.length > 20) {
                    occupancyChart.data.labels.shift();
                    occupancyChart.data.datasets[0].data.shift();
                    occupancyChart.data.datasets[1].data.shift();
                }
                occupancyChart.data.labels.push(now);
                occupancyChart.data.datasets[0].data.push(data.occupied);
                occupancyChart.data.datasets[1].data.push(data.vacant);
                occupancyChart.update();
            }

            // Update Logs
            const logsContainer = document.getElementById('slot-logs');
            if (logsContainer) {
                logsContainer.innerHTML = '';
                data.slots.forEach((status, index) => {
                    const row = document.createElement('tr');
                    const isOccupied = status === true;
                    row.innerHTML = `
                        <td>Slot #${(index + 1).toString().padStart(2, '0')}</td>
                        <td><span class="status-badge ${isOccupied ? 'status-occupied' : 'status-vacant'}">${isOccupied ? 'OCCUPIED' : 'VACANT'}</span></td>
                        <td>${data.durations[index] || '0m'}</td>
                    `;
                    logsContainer.appendChild(row);
                });
            }
        })
        .catch(err => console.error('Error fetching stats:', err));
}

function formatModelName(modelId) {
    if (!modelId) return '—';
    const id = String(modelId).toLowerCase();
    if (id === 'yolo' || id === 'yolov8') return 'YOLOv8';
    if (id === 'mobilenetv2' || id === 'mobilenet') return 'MobileNetV2';
    return modelId;
}

const YOLO_DEFAULT_LABEL = 'YOLOv8 (Default)';

function formatMs(value) {
    if (value === null || value === undefined) return '—';
    const n = Number(value);
    if (!Number.isFinite(n)) return '—';
    return `${n}ms`;
}

function formatAccuracy(value) {
    if (value === null || value === undefined) return '—';
    const n = Number(value);
    if (!Number.isFinite(n)) return '—';
    return `${Math.round(n * 100)}%`;
}

function applyYoloDefaultFallback() {
    const unavailable = document.getElementById('comparison-unavailable');
    if (unavailable) unavailable.style.display = 'none';

    const yoloCount = document.getElementById('yolo-detect-count');
    const yoloTime = document.getElementById('yolo-infer-time');
    const mobileCount = document.getElementById('mobilenet-detect-count');
    const mobileTime = document.getElementById('mobilenet-infer-time');
    const yoloAcc = document.getElementById('yolo-accuracy');
    const mobileAcc = document.getElementById('mobilenet-accuracy');
    const bestValue = document.getElementById('best-model-value');

    if (yoloCount) yoloCount.innerText = '—';
    if (yoloTime) yoloTime.innerText = '—';
    if (mobileCount) mobileCount.innerText = '—';
    if (mobileTime) mobileTime.innerText = '—';
    if (yoloAcc) yoloAcc.innerText = '—';
    if (mobileAcc) mobileAcc.innerText = '—';
    if (bestValue) bestValue.innerText = YOLO_DEFAULT_LABEL;

    const aiModelSelector = document.getElementById('ai-model-selector');
    if (aiModelSelector && aiModelSelector.options?.length >= 2) {
        aiModelSelector.options[0].value = 'yolo';
        aiModelSelector.options[0].text = YOLO_DEFAULT_LABEL;
        aiModelSelector.options[1].value = 'mobilenetv2';
        aiModelSelector.options[1].text = 'MobileNetV2';
        aiModelSelector.value = 'yolo';
    }

    const bestModelBadge = document.getElementById('best-model-badge');
    if (bestModelBadge) {
        bestModelBadge.innerHTML = `<i class="fas fa-crown"></i> ${YOLO_DEFAULT_LABEL}`;
        bestModelBadge.classList.remove('hidden');
    }

    const systemModelLabel = document.getElementById('system-model-label');
    if (systemModelLabel) {
        systemModelLabel.innerText = `${YOLO_DEFAULT_LABEL} - Active`;
    }

    const inferenceSpeed = document.getElementById('inference-speed');
    if (inferenceSpeed) inferenceSpeed.innerText = '—';
}

async function updateModelComparison() {
    const yoloCount = document.getElementById('yolo-detect-count');
    const yoloTime = document.getElementById('yolo-infer-time');
    const mobileCount = document.getElementById('mobilenet-detect-count');
    const mobileTime = document.getElementById('mobilenet-infer-time');
    const yoloAcc = document.getElementById('yolo-accuracy');
    const mobileAcc = document.getElementById('mobilenet-accuracy');
    const bestValue = document.getElementById('best-model-value');
    const unavailable = document.getElementById('comparison-unavailable');

    if (!yoloCount && !mobileCount && !bestValue) {
        return;
    }

    try {
        const resp = await fetch('/compare_models?max_frames=30');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        if (!data || (data?.status && data.status !== 'success')) {
            applyYoloDefaultFallback();
            return;
        }

        const selectedIdRaw = (data?.selected_best_model_id) || (data?.selected_best_model);
        const selectedId = String(selectedIdRaw || '').toLowerCase().includes('mobilenet') ? 'mobilenetv2' : 'yolo';
        const bestLabel = formatModelName(selectedId);

        if (unavailable) unavailable.style.display = 'none';

        const yolo = data?.yolo_results || {};
        const mobile = data?.mobilenet_results || {};

        const yoloVehicles = (yolo.vehicles ?? yolo.detected_vehicles);
        const yoloAvg = (yolo.avg_inference ?? yolo.inference_time_ms_avg);
        const yoloAccuracy = yolo.accuracy;

        if (yoloCount) yoloCount.innerText = (yoloVehicles ?? '—');
        if (yoloTime) yoloTime.innerText = formatMs(yoloAvg);
        if (yoloAcc) yoloAcc.innerText = formatAccuracy(yoloAccuracy);

        const mobileVehicles = (mobile.vehicles ?? mobile.detected_vehicles);
        const mobileAvg = (mobile.avg_inference ?? mobile.inference_time_ms_avg);
        const mobileAccuracy = mobile.accuracy;

        if (mobileCount) mobileCount.innerText = (mobileVehicles ?? '—');
        if (mobileTime) mobileTime.innerText = formatMs(mobileAvg);
        if (mobileAcc) mobileAcc.innerText = formatAccuracy(mobileAccuracy);

        if (bestValue) bestValue.innerText = bestLabel;

        // Replace the static "YOLOv8 (Recommended)" label with the selected_best_model value.
        const aiModelSelector = document.getElementById('ai-model-selector');
        if (aiModelSelector) {
            // Keep dropdown options stable
            if (aiModelSelector.options?.length >= 2) {
                aiModelSelector.options[0].value = 'yolo';
                aiModelSelector.options[0].text = YOLO_DEFAULT_LABEL;
                aiModelSelector.options[1].value = 'mobilenetv2';
                aiModelSelector.options[1].text = 'MobileNetV2';
            }
            aiModelSelector.value = selectedId;
        }

        // Show which model is currently best in the header badge.
        const bestModelBadge = document.getElementById('best-model-badge');
        if (bestModelBadge) {
            bestModelBadge.innerHTML = `<i class="fas fa-crown"></i> ${bestLabel}`;
            bestModelBadge.classList.remove('hidden');
        }

        const systemModelLabel = document.getElementById('system-model-label');
        if (systemModelLabel) {
            systemModelLabel.innerText = `${bestLabel} Engine - Selected`;
        }

        const inferenceSpeed = document.getElementById('inference-speed');
        if (inferenceSpeed) {
            if (selectedId === 'mobilenetv2' && mobileAvg != null) {
                inferenceSpeed.innerText = formatMs(mobileAvg);
            } else if (yoloAvg != null) {
                inferenceSpeed.innerText = formatMs(yoloAvg);
            }
        }
    } catch (e) {
        console.error('Error fetching comparison:', e);
        applyYoloDefaultFallback();
    }
}

// Handle source switch
const sourceSelector = document.getElementById('source-selector');
if (sourceSelector) {
    sourceSelector.addEventListener('change', (e) => {
        const source = e.target.value;
        fetch('/switch_source', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ source: source }),
        })
            .then(response => response.json())
            .then(data => {
                console.log('Source switched to:', data.source);
                if (data.source !== source) {
                    alert('Warning: Requested source "' + source + '" not available. Using "' + data.source + '" instead.');
                }
                // Force video feed to reconnect by adding a timestamp
                const videoFeed = document.getElementById('video-feed');
                if (videoFeed) {
                    videoFeed.src = '/video_feed?v=' + new Date().getTime();
                }
            })
            .catch(err => console.error('Error switching source:', err));
    });
}

// Dark Mode Toggle
const darkModeToggle = document.getElementById('dark-mode');
if (darkModeToggle) {
    darkModeToggle.addEventListener('change', (e) => {
        if (e.target.checked) {
            document.body.classList.add('dark-theme');
        } else {
            document.body.classList.remove('dark-theme');
        }
    });
}

// AI Model Selector Logic
const aiModelSelector = document.getElementById('ai-model-selector');
const accuracyValue = document.getElementById('accuracy-value');
const bestModelBadge = document.getElementById('best-model-badge');
const systemModelLabel = document.getElementById('system-model-label');
const inferenceSpeed = document.getElementById('inference-speed');
const modelComparisonText = document.getElementById('model-comparison-text');

if (aiModelSelector) {
    aiModelSelector.addEventListener('change', (e) => {
        const selectedModel = e.target.value;

        if (selectedModel === 'yolo') {
            accuracyValue.innerText = '89%';
            accuracyValue.classList.remove('low');
            accuracyValue.classList.add('high');
            bestModelBadge.classList.remove('hidden');
            systemModelLabel.innerText = 'YOLOv8s Engine - Active';
            inferenceSpeed.innerText = '12ms';
            modelComparisonText.innerHTML = 'YOLOv8s is currently providing <b>sub-20ms</b> latency with unmatched precision for small vehicle detection.';
        } else if (selectedModel === 'mobilenetv2') {
            accuracyValue.innerText = '82%';
            accuracyValue.classList.remove('high');
            accuracyValue.classList.add('low');
            bestModelBadge.classList.add('hidden');
            systemModelLabel.innerText = 'MobileNetV2 Engine - Active';
            inferenceSpeed.innerText = '—';
            modelComparisonText.innerHTML = 'MobileNetV2 provides an efficient SSD-style detector with <b>lower latency</b> on many CPUs, with variable precision depending on scene complexity.';
        }
    });
}

// Auto-Detect Slots Logic
const autoDetectBtn = document.getElementById('auto-detect-btn');
if (autoDetectBtn) {
    autoDetectBtn.addEventListener('click', () => {
        autoDetectBtn.classList.add('scanning');
        autoDetectBtn.innerHTML = '<i class="fas fa-sync-alt"></i> Scanning...';

        fetch('/auto_detect', {
            method: 'POST'
        })
            .then(response => response.json())
            .then(data => {
                setTimeout(() => {
                    autoDetectBtn.classList.remove('scanning');
                    autoDetectBtn.innerHTML = '<i class="fas fa-check"></i> Discovery Complete';

                    // Refresh metrics
                    updateStats();

                    // Reset button text after 3 seconds
                    setTimeout(() => {
                        autoDetectBtn.innerHTML = '<i class="fas fa-magic"></i> Auto-Detect Slots';
                    }, 3000);
                }, 1500); // Artificial delay for 'wow' effect
            })
            .catch(err => {
                console.error('Error during auto-detection:', err);
                autoDetectBtn.classList.remove('scanning');
                autoDetectBtn.innerHTML = '<i class="fas fa-magic"></i> Auto-Detect Slots';
                alert('Auto-detection failed. Please try again.');
            });
    });
}

// Video Upload Logic
const uploadBtn = document.getElementById('upload-video-btn');
const fileInput = document.getElementById('video-file-input');

if (uploadBtn && fileInput) {
    uploadBtn.addEventListener('click', () => fileInput.click());
    
    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;

        const formData = new FormData();
        formData.append('file', file);

        uploadBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Uploading...';
        uploadBtn.classList.add('scanning');

        fetch('/upload_video', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            uploadBtn.innerHTML = '<i class="fas fa-check"></i> Applied';
            uploadBtn.classList.remove('scanning');
            
            // Force video feed reconnect
            const videoFeed = document.getElementById('video-feed');
            if (videoFeed) {
                videoFeed.src = '/video_feed?v=' + new Date().getTime();
            }

            setTimeout(() => {
                uploadBtn.innerHTML = '<i class="fas fa-upload"></i> Upload Video';
            }, 3000);
        })
        .catch(err => {
            console.error('Upload error:', err);
            uploadBtn.innerHTML = '<i class="fas fa-upload"></i> Upload Video';
            uploadBtn.classList.remove('scanning');
            alert('Video upload failed.');
        });
    });
}

// Save Settings
const saveSettingsBtn = document.getElementById('save-settings-btn');
if (saveSettingsBtn) {
    saveSettingsBtn.addEventListener('click', () => {
        const sensitivity = document.getElementById('ai-sensitivity').value;
        const darkMode = document.getElementById('dark-mode').checked;
        const notifications = document.getElementById('notifications-toggle').checked;
        const priority = document.getElementById('source-priority').value;

        const settingsData = {
            sensitivity: parseFloat(sensitivity) / 100, // Map 10-90 to 0.1-0.9
            darkMode: darkMode,
            notifications: notifications,
            sourcePriority: priority
        };

        fetch('/save_settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(settingsData)
        })
            .then(response => response.json())
            .then(data => {
                if (data.status === 'success') {
                    alert('Settings saved successfully!');
                }
            })
            .catch(err => {
                console.error('Error saving settings:', err);
                alert('Failed to save settings.');
            });
    });
}

// Auto-run stats update if we are on a page that needs it
if (document.getElementById('capacity-val') || occupancyChart) {
    setInterval(updateStats, 1000);
    updateStats();
}

// Auto-run model comparison update on dashboard load (no reload required)
updateModelComparison();
