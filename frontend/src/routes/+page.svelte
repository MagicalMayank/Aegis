<script lang="ts">
  import { onMount } from 'svelte';
  import AlertBanner from '$lib/components/AlertBanner.svelte';
  import MetricCard from '$lib/components/MetricCard.svelte';
  import Modal from '$lib/components/Modal.svelte';
  import SHAPForcePlot from '$lib/components/SHAPForcePlot.svelte';
  import ThreatGauge from '$lib/components/ThreatGauge.svelte';
  import TransactionStream, { type StreamTxn } from '$lib/components/TransactionStream.svelte';
  import { toasts } from '$lib/stores/toast';
  import { API_BASE, apiFetch, formatUSD, threatBadgeClass } from '$lib/utils/api';

  interface KPIs {
    transactions_today: number;
    fraud_detected_count: number;
    fraud_prevented_usd: number;
    alert_precision_7d: number;
    model_health_score: number;
    threat_index: number;
    champion_model: string;
  }

  let kpis = $state<KPIs>({
    transactions_today: 0,
    fraud_detected_count: 0,
    fraud_prevented_usd: 0,
    alert_precision_7d: 0.98,
    model_health_score: 98.2,
    threat_index: 28,
    champion_model: 'blending_ensemble'
  });

  let streamItems = $state<StreamTxn[]>([]);
  let alerts = $state<any[]>([]);
  let detailOpen = $state(false);
  let detailData = $state<any>(null);

  async function loadDashboard() {
    try {
      const [k, highTxns, allTxns] = await Promise.all([
        apiFetch<KPIs>('/api/v1/transactions/kpis'),
        apiFetch<{ items: any[] }>('/api/v1/transactions?limit=8&risk_level=CRITICAL'),
        apiFetch<{ items: StreamTxn[] }>('/api/v1/transactions?limit=15')
      ]);
      kpis = k;
      alerts = highTxns.items;
      streamItems = allTxns.items;
    } catch {
      toasts.push('Backend offline — start FastAPI on :8000 for live telemetry', 'warning');
    }
  }

  async function handleTriage(id: string, action: 'APPROVED' | 'REJECTED' | 'INVESTIGATING') {
    try {
      await apiFetch('/api/v1/transactions/triage', {
        method: 'POST',
        body: JSON.stringify({ transaction_ids: [id], action })
      });
      alerts = alerts.map((a) => (a.transaction_id === id ? { ...a, status: action } : a));
      toasts.push(`Transaction ${id} marked ${action}`, 'success');
    } catch (e) {
      toasts.push(`Triage failed: ${(e as Error).message}`, 'error');
    }
  }

  async function inspectTransaction(txnId: string) {
    try {
      detailData = await apiFetch(`/api/v1/explain/${txnId}`);
      detailOpen = true;
    } catch {
      toasts.push(`No SHAP explanation cached for ${txnId}`, 'warning');
    }
  }

  onMount(() => {
    loadDashboard();
    const es = new EventSource(`${API_BASE}/api/v1/transactions/stream?events=25`);
    es.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data) as StreamTxn;
        streamItems = [parsed, ...streamItems].slice(0, 25);
      } catch {
        // ignore malformed chunk
      }
    };
    es.onerror = () => es.close();
    return () => es.close();
  });
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-4">
    <div>
      <h1>Command Center</h1>
      <p class="text-sm text-[#94A3B8] mt-1">
        Real-time fraud surveillance · Champion: <span class="font-mono text-[#A78BFA]">{kpis.champion_model}</span>
      </p>
    </div>
    <button
      type="button"
      onclick={loadDashboard}
      class="aegis-btn px-4 py-2 rounded-lg bg-violet hover:bg-violet-dark text-sm font-medium text-white shadow-violetGlow"
    >
      Refresh Telemetry
    </button>
  </div>

  {#if kpis.threat_index >= 55}
    <AlertBanner
      severity="high"
      title="Elevated Fraud Velocity Detected"
      message="Automated monitoring indicates concentrated high-risk clusters. Review queued CRITICAL alerts below."
    />
  {/if}

  <div class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
    <MetricCard label="Transactions Tracked" value={kpis.transactions_today} delta="LIVE" />
    <MetricCard
      label="Fraud Detected"
      value={kpis.fraud_detected_count}
      delta={formatUSD(kpis.fraud_prevented_usd)}
      accent="#EF4444"
    />
    <MetricCard
      label="7-Day Alert Precision"
      value={kpis.alert_precision_7d * 100}
      decimals={1}
      suffix="%"
      delta="SLA > 80%"
      accent="#22C55E"
    />
    <MetricCard
      label="Model Health Score"
      value={kpis.model_health_score}
      decimals={1}
      suffix="/100"
      delta="PR-AUC"
      accent="#8B5CF6"
    />
  </div>

  <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
    <div class="lg:col-span-4 space-y-6">
      <ThreatGauge score={kpis.threat_index} />

      <div class="aegis-card p-5 space-y-3">
        <div class="flex items-center justify-between">
          <h3>Recent Critical Alerts</h3>
          <span class="text-xs font-mono text-[#94A3B8]">{alerts.length} queued</span>
        </div>
        <div class="space-y-2.5 max-h-[300px] overflow-y-auto pr-1">
          {#each alerts as alert (alert.transaction_id)}
            <div class="p-3 rounded-lg bg-abyss border border-white/10 space-y-2">
              <div class="flex items-center justify-between gap-2">
                <button
                  type="button"
                  onclick={() => inspectTransaction(alert.transaction_id)}
                  class="font-mono text-xs text-[#A78BFA] hover:underline"
                >
                  {alert.transaction_id}
                </button>
                <span class={`text-[11px] font-mono px-2 py-0.5 rounded border ${threatBadgeClass(alert.risk_level)}`}>
                  {(alert.fraud_probability * 100).toFixed(1)}%
                </span>
              </div>
              <div class="flex items-center justify-between text-xs text-[#94A3B8]">
                <span>{alert.user_id} · {formatUSD(alert.amount)}</span>
                <span class="font-mono">{alert.status}</span>
              </div>
              <div class="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  onclick={() => handleTriage(alert.transaction_id, 'APPROVED')}
                  class="aegis-btn flex-1 py-1 rounded text-xs bg-[#22C55E]/15 text-[#22C55E] border border-[#22C55E]/30"
                >
                  Approve
                </button>
                <button
                  type="button"
                  onclick={() => handleTriage(alert.transaction_id, 'REJECTED')}
                  class="aegis-btn flex-1 py-1 rounded text-xs bg-[#EF4444]/15 text-[#EF4444] border border-[#EF4444]/30"
                >
                  Reject
                </button>
                <button
                  type="button"
                  onclick={() => inspectTransaction(alert.transaction_id)}
                  class="aegis-btn flex-1 py-1 rounded text-xs bg-violet/20 text-[#A78BFA] border border-violet/40"
                >
                  Investigate
                </button>
              </div>
            </div>
          {/each}
        </div>
      </div>
    </div>

    <div class="lg:col-span-8">
      <TransactionStream items={streamItems} onSelect={(t) => inspectTransaction(t.transaction_id)} />
    </div>
  </div>
</div>

<Modal open={detailOpen} title="Alert Explainability & SHAP Breakdown" onClose={() => (detailOpen = false)}>
  {#if detailData}
    <div class="space-y-4">
      <div class="p-4 rounded-lg bg-abyss border border-violet/30">
        <div class="text-xs font-mono text-[#94A3B8]">NATURAL-LANGUAGE RATIONALE</div>
        <p class="text-sm text-[#F8FAFC] mt-1">{detailData.natural_language_explanation}</p>
      </div>
      <SHAPForcePlot
        baseValue={detailData.shap?.base_value ?? 0}
        predictionProb={detailData.fraud_probability ?? 0}
        contributions={detailData.shap?.contributions ?? []}
      />
    </div>
  {/if}
</Modal>
