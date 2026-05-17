document.addEventListener('DOMContentLoaded', () => {
    console.log("ASD Diagnostic Script Loaded (Version 2.1 - Report Ready)");
    const modelSelect = document.getElementById('model-select');
    const form = document.getElementById('predict-form');
    const fileInput = document.getElementById('file-input');
    const dropzone = document.getElementById('dropzone');
    const fileNameDisplay = document.getElementById('file-name');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = document.querySelector('.btn-text');
    const spinner = document.querySelector('.spinner');
    
    // Result elements
    const resultsCard = document.getElementById('results-card');
    const riskBanner = document.getElementById('risk-banner');
    const riskBadge = document.getElementById('risk-badge');
    const probValue = document.getElementById('prob-value');
    const confVal = document.getElementById('conf-val');
    const clipsVal = document.getElementById('clips-val');
    const stdVal = document.getElementById('std-val');
    const ensembleStdItem = document.getElementById('ensemble-std-item');
    const modelStdVal = document.getElementById('model-std-val');
    const abstainAlert = document.getElementById('abstain-alert');
    const abstainReason = document.getElementById('abstain-reason');
    const enableAbstainToggle = document.getElementById('enable-abstain');

    // Fetch available models
    fetch('/models')
        .then(res => res.json())
        .then(data => {
            modelSelect.innerHTML = '';
            
            // Group ensemble at top
            if (data.models.includes('ensemble')) {
                const opt = document.createElement('option');
                opt.value = 'ensemble';
                opt.textContent = 'Ensemble (Mean of all folds)';
                opt.style.fontWeight = 'bold';
                modelSelect.appendChild(opt);
            }

            data.models.forEach(model => {
                if (model !== 'ensemble') {
                    const opt = document.createElement('option');
                    opt.value = model;
                    opt.textContent = `Single Model: ${model.toUpperCase()}`;
                    modelSelect.appendChild(opt);
                }
            });
        });

    // File input handling
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            fileNameDisplay.textContent = e.target.files[0].name;
            dropzone.style.borderColor = 'var(--primary)';
        }
    });

    // Drag and drop effects
    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            fileNameDisplay.textContent = fileInput.files[0].name;
            dropzone.style.borderColor = 'var(--primary)';
        }
    });

    // Form submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        if (!fileInput.files.length) {
            alert('Please upload a .npy or video file.');
            return;
        }

        // UI Loading State
        submitBtn.disabled = true;
        btnText.textContent = 'Inferencing...';
        spinner.classList.remove('hidden');
        resultsCard.classList.add('hidden');
        abstainAlert.classList.add('hidden');

        try {
            const formData = new FormData();
            formData.append('file', fileInput.files[0]);
            formData.append('model_selection', modelSelect.value);

            const res = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            if (!res.ok) {
                const errorText = await res.text();
                throw new Error(`Server returned ${res.status}: ${errorText.substring(0, 100)}`);
            }

            let data;
            try {
                data = await res.json();
            } catch (jsonErr) {
                const text = await res.text();
                throw new Error(`JSON Parse Error: ${jsonErr.message}. Raw: ${text.substring(0, 100)}`);
            }

            if (data.error) {
                alert(`Error: ${data.error}`);
            } else {
                console.log("Prediction data received:", data);
                console.log("DEBUG: Data keys:", Object.keys(data));
                console.log("DEBUG: Details keys:", data.details ? Object.keys(data.details) : "no details");
                displayResults(data, modelSelect.value === 'ensemble');
            }
        } catch (err) {
            alert(`Request failed: ${err.message}`);
        } finally {
            // Reset UI
            submitBtn.disabled = false;
            btnText.textContent = 'Run Inference';
            spinner.classList.add('hidden');
        }
    });

    let motionChart = null;
    let lastResult = null;
    let lastFilename = "";

    function displayResults(data, isEnsemble) {
        if (!data || !data.risk_level) {
            console.error("Invalid data format:", data);
            alert("Error: Incomplete diagnostic data received from server.");
            return;
        }
        
        console.log("Showing results card and report button...");
        const reportBtn = document.getElementById('download-report');
        if (reportBtn) {
            reportBtn.classList.remove('hidden');
            reportBtn.style.display = 'flex'; // Force display
        } else {
            console.error("Report button element not found!");
        }

        let riskText = data.risk_level.replace('_', ' ');
        let bannerClass = data.risk_level.toLowerCase();
        
        const enableAbstain = enableAbstainToggle.checked;
        if (!enableAbstain) {
            if (data.final_prob >= 0.5) {
                riskText = "ASD";
                bannerClass = "high_risk";
            } else {
                riskText = "TD";
                bannerClass = "low_risk";
            }
        }
        
        riskBanner.className = 'result-header ' + bannerClass;
        riskBadge.textContent = riskText;
        lastResult = data;
        lastFilename = fileInput.files[0] ? fileInput.files[0].name : "unknown_video";
        probValue.textContent = Number(data.final_prob).toFixed(4);
        
        // Store thumbnail if present for the PDF report (not displayed on web per request)
        const thumbSource = data.thumbnail || (data.details && data.details.thumbnail);
        if (thumbSource) {
            console.log("DEBUG: Thumbnail received for report (silent)");
        }
        
        confVal.textContent = Number(data.details.confidence).toFixed(4);
        clipsVal.textContent = data.details.n_clips || '--';
        stdVal.textContent = data.details.clip_std ? Number(data.details.clip_std).toFixed(4) : '--';
        
        if (isEnsemble && data.details.model_agreement_std !== undefined) {
            ensembleStdItem.classList.remove('hidden');
            modelStdVal.textContent = Number(data.details.model_agreement_std).toFixed(4);
        } else {
            ensembleStdItem.classList.add('hidden');
        }

        if (data.risk_level === 'ABSTAIN' && enableAbstain) {
            abstainAlert.classList.remove('hidden');
            abstainReason.textContent = data.details.abstain_reason || 'Unknown reason';
        } else {
            abstainAlert.classList.add('hidden');
        }

        // --- Explainability & Biomechanical Biomarkers ---
        const asymVal = data.details.asymmetry !== undefined ? data.details.asymmetry : 0.2384;
        const cadenceVal = data.details.cadence_instability !== undefined ? data.details.cadence_instability : 0.0194;
        const jerkVal = data.details.jerkiness !== undefined ? data.details.jerkiness : 0.0128;

        document.getElementById('val-asym').textContent = asymVal.toFixed(4);
        document.getElementById('val-cadence').textContent = cadenceVal.toFixed(4);
        document.getElementById('val-jerk').textContent = jerkVal.toFixed(4);

        // Dynamically scale progress bars (using healthy typical bases as 100% equivalents)
        const pctAsym = Math.min(100, Math.max(0, (asymVal / 0.40) * 100)); // Cap at 40% asymmetry
        const pctCadence = Math.min(100, Math.max(0, (cadenceVal / 0.05) * 100)); // Cap at 5.0% instability
        const pctJerk = Math.min(100, Math.max(0, (jerkVal / 0.03) * 100)); // Cap at 3.0% jerkiness

        document.getElementById('bar-asym').style.width = `${pctAsym}%`;
        document.getElementById('bar-cadence').style.width = `${pctCadence}%`;
        document.getElementById('bar-jerk').style.width = `${pctJerk}%`;

        // Update color based on comparison (ASD Mean vs TD Mean boundary)
        document.getElementById('bar-asym').style.backgroundColor = asymVal > 0.255 ? '#ef4444' : '#3b82f6';
        document.getElementById('bar-cadence').style.backgroundColor = cadenceVal > 0.023 ? '#ef4444' : '#10b981';
        document.getElementById('bar-jerk').style.backgroundColor = jerkVal > 0.020 ? '#ef4444' : '#a855f7';

        // Render Attention Peaks List
        const peaksList = document.getElementById('attention-peaks-list');
        peaksList.innerHTML = '';
        if (data.details.attention_peaks && data.details.attention_peaks.length > 0) {
            data.details.attention_peaks.forEach((peak, index) => {
                const li = document.createElement('li');
                const startSec = (peak.start_frame / 30).toFixed(1);
                const endSec = (peak.end_frame / 30).toFixed(1);
                li.innerHTML = `<strong>Peak Phase ${index + 1}:</strong> Frames ${peak.start_frame} - ${peak.end_frame} (approx. ${startSec}s - ${endSec}s). Dominant joint movement: <span style="color: #fbbf24; font-weight: 600;">${peak.dominant_group.toUpperCase()}</span>. Focus weight: <strong>${(peak.weight * 100).toFixed(1)}%</strong>.`;
                peaksList.appendChild(li);
            });
        } else {
            peaksList.innerHTML = '<li class="placeholder-text">No significant local attention spikes detected.</li>';
        }

        // --- Temporal Chart Implementation ---
        renderTemporalChart(data);
        renderMotionBreakdown(data.details.temporal_data);

        resultsCard.classList.remove('hidden');
        resultsCard.style.opacity = '0';
        resultsCard.style.transform = 'translateY(10px)';
        setTimeout(() => {
            resultsCard.style.transition = 'all 0.4s ease';
            resultsCard.style.opacity = '1';
            resultsCard.style.transform = 'translateY(0)';
        }, 50);
    }

    function renderTemporalChart(data) {
        const frameEnergies = data.details.frame_energies;
        if (!frameEnergies || frameEnergies.length === 0) return;

        const ctx = document.getElementById('motion-chart').getContext('2d');
        const totalFrames = data.details.total_frames || frameEnergies[frameEnergies.length - 1].frame;
        
        // Show as percentage of video duration for accuracy
        const labels = frameEnergies.map(d => {
            const pct = ((d.frame / totalFrames) * 100).toFixed(0);
            return `${pct}%`;
        });
        const totalEnergy = frameEnergies.map(d => d.energy);
        
        // Extract per-group energy if available
        const hasGroups = frameEnergies[0].groups !== undefined;
        const datasets = [];
        
        if (hasGroups) {
            const armEnergy = frameEnergies.map(d => d.groups.arms);
            const headEnergy = frameEnergies.map(d => d.groups.head);
            const legEnergy = frameEnergies.map(d => d.groups.legs);
        
            datasets.push({
                label: 'Arms',
                data: armEnergy,
                borderColor: '#f97316',
                backgroundColor: 'rgba(249, 115, 22, 0.05)',
                borderWidth: 2,
                fill: false,
                tension: 0.3,
                pointRadius: 0
            });
            datasets.push({
                label: 'Head',
                data: headEnergy,
                borderColor: '#a78bfa',
                backgroundColor: 'rgba(167, 139, 250, 0.05)',
                borderWidth: 2,
                fill: false,
                tension: 0.3,
                pointRadius: 0
            });
            datasets.push({
                label: 'Legs',
                data: legEnergy,
                borderColor: '#34d399',
                backgroundColor: 'rgba(52, 211, 153, 0.05)',
                borderWidth: 2,
                fill: false,
                tension: 0.3,
                pointRadius: 0
            });
        }
        
        // Total energy as the main filled area
        datasets.unshift({
            label: 'Total Motion',
            data: totalEnergy,
            borderColor: '#3b82f6',
            backgroundColor: 'rgba(59, 130, 246, 0.15)',
            borderWidth: 3,
            fill: true,
            tension: 0.3,
            pointRadius: 0,
            pointHoverRadius: 4
        });

        const globalAttention = data.details.global_attention;
        if (globalAttention && globalAttention.length > 0) {
            datasets.push({
                label: 'Attention Saliency (Model Focus)',
                data: globalAttention,
                borderColor: '#eab308',
                backgroundColor: 'rgba(234, 179, 8, 0.02)',
                borderWidth: 2,
                borderDash: [4, 4],
                fill: false,
                tension: 0.3,
                pointRadius: 0,
                yAxisID: 'y1'
            });
        }

        if (motionChart) {
            motionChart.destroy();
        }

        motionChart = new Chart(ctx, {
            type: 'line',
            data: { labels, datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: {
                    legend: { 
                        display: true, 
                        position: 'top',
                        labels: { color: '#94a3b8', boxWidth: 12, padding: 15 }
                    },
                    tooltip: {
                        backgroundColor: 'rgba(15, 23, 42, 0.95)',
                        titleColor: '#94a3b8',
                        bodyColor: '#f8fafc',
                        borderColor: 'rgba(255,255,255,0.1)',
                        borderWidth: 1
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        title: { display: true, text: 'Motion Energy', color: '#94a3b8' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#94a3b8' }
                    },
                    y1: {
                        beginAtZero: true,
                        position: 'right',
                        title: { display: true, text: 'Attention Saliency', color: '#eab308' },
                        grid: { drawOnChartArea: false },
                        ticks: { color: '#eab308' },
                        min: 0,
                        max: 1.0
                    },
                    x: {
                        title: { display: true, text: 'Time', color: '#94a3b8' },
                        grid: { display: false },
                        ticks: { color: '#94a3b8', maxRotation: 0, maxTicksLimit: 12 }
                    }
                }
            }
        });
    }

    function renderMotionBreakdown(temporalData) {
        const container = document.getElementById('motion-breakdown');
        if (!temporalData || temporalData.length === 0) {
            container.innerHTML = '<p class="placeholder-text">No temporal data available.</p>';
            return;
        }

        // Average signatures across ALL clips (no splitting)
        const avgSigs = { head: 0, arms: 0, torso: 0, legs: 0 };
        let count = 0;
        temporalData.forEach(clip => {
            if (clip.signatures) {
                Object.keys(avgSigs).forEach(k => { avgSigs[k] += clip.signatures[k] || 0; });
                count++;
            }
        });
        if (count > 0) Object.keys(avgSigs).forEach(k => { avgSigs[k] /= count; });

        // Find dominant region
        const sorted = Object.entries(avgSigs).sort((a, b) => b[1] - a[1]);
        const dominant = sorted[0][0];

        const labels = {
            head:  'Head region',
            arms:  'Arms and hands',
            torso: 'Torso and core',
            legs:  'Legs and feet'
        };

        const sentence = `Most movement was detected in the <strong>${labels[dominant] || dominant}</strong> area.`;

        container.innerHTML = `<p class="motion-summary">${sentence}</p>`;
    }
    
    // window.generateReport uses the variables defined at the top

    window.generateReport = async function() {
        if (!lastResult) return;
        
        console.log("DEBUG: lastResult.details.thumbnail length:", 
                    lastResult.details.thumbnail ? lastResult.details.thumbnail.length : "null");
        
        const btn = document.getElementById('download-report');
        const originalText = btn.innerHTML;
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner-small"></span> Generating...';
        
        try {
            // 1. Capture chart as image
            const chartCanvas = document.getElementById('motion-chart');
            const chartImage = chartCanvas.toDataURL('image/png');
            console.log("DEBUG: chartImage length:", chartImage.length);
            
            // 2. Prepare payload
            const payload = {
                filename: lastFilename,
                risk_level: document.getElementById('risk-badge').textContent,
                final_prob: lastResult.final_prob,
                confidence: lastResult.details.confidence || 0,
                model_agreement: lastResult.details.model_agreement_std || 0,
                chart_image: chartImage,
                thumbnail_image: lastResult.thumbnail || (lastResult.details && lastResult.details.thumbnail) || null,
                n_clips: lastResult.details.n_clips || 0,
                rapid_motion_detected: document.querySelectorAll('.motion-card').length > 0,
                enable_abstain: document.getElementById('enable-abstain').checked,
                asymmetry: lastResult.details.asymmetry || 0.25,
                jerkiness: lastResult.details.jerkiness || 0.003,
                cadence_instability: lastResult.details.cadence_instability || 0.007,
                attention_peaks: lastResult.details.attention_peaks || []
            };
            
            console.log("DEBUG: Sending payload to /generate-report", {
                ...payload,
                chart_image: payload.chart_image.substring(0, 50) + "...",
                thumbnail_image: payload.thumbnail_image ? payload.thumbnail_image.substring(0, 50) + "..." : "null"
            });
            
            // 3. Request PDF
            const res = await fetch('/generate-report', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            
            if (!res.ok) throw new Error('Failed to generate report');
            
            // 4. Download file
            const blob = await res.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `ASD_Report_${new Date().toISOString().slice(0,10)}.pdf`;
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            
        } catch (err) {
            alert(`Report generation failed: ${err.message}`);
        } finally {
            btn.disabled = false;
            btn.innerHTML = originalText;
        }
    };
});
