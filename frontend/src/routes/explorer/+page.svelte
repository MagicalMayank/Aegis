<script lang="ts">
  import { onMount } from 'svelte';
  import DataTable, { type TxnRow } from '$lib/components/DataTable.svelte';
  import Modal from '$lib/components/Modal.svelte';
  import SHAPForcePlot from '$lib/components/SHAPForcePlot.svelte';
  import { toasts } from '$lib/stores/toast';
  import { apiFetch, formatUSD, threatBadgeClass } from '$lib/utils/api';

  let rows = $state<TxnRow[]>([]);
  let total = $state(0);
  let search = $state('');
  let riskFilter = $state('');
  let minAmount = $state('');
  let selectedIds = $state<string[]>([]);
  let analystName = $state('analyst_1');

  let inspectOpen = $state(false);
  let activeRow = $state<TxnRow | null>(null);
  let explanation = $state<any>(null);

  async function fetchTransactions() {
    const params = new URLSearchParams({ limit: '50', offset: '0' });
    if (search.trim()) params.set('search', search.trim());
    if (riskFilter) params.set('risk_level', riskFilter);
    if (minAmount) params.set('min_amount', minAmount);
    try {
      const res = await apiFetch<{ total: number; items: TxnRow[] }>(`/api/v1/transactions?${params}`);
      rows = res.items;
      total = res.total;
    } catch (e) {
      toasts.push(`Failed to load transactions: ${(e as Error).message}`, 'error');
    }
  }

  function toggleSelect(id: string) {
    selectedIds = selectedIds.includes(id)
      ? selectedIds.filter((x) => x !== id)
      : [...selectedIds, id];
  }

  async function batchAction(action: 'APPROVED' | 'ASSIGNED') {
    if (!selectedIds.length) {
      toasts.push('Select at least one transaction first', 'warning');
      return;
    }
    try {
      await apiFetch('/api/v1/transactions/triage', {
        method: 'POST',
        body: JSON.stringify({
          transaction_ids: selectedIds,
          action,
          assigned_analyst: action === 'ASSIGNED' ? analystName : undefined
        })
      });
      toasts.push(`Updated ${selectedIds.length} transaction(s) → ${action}`, 'success');
      selectedIds = [];
      await fetchTransactions();
    } catch (e) {
      toasts.push(`Batch update failed: ${(e as Error).message}`, 'error');
    }
  }

  function exportCsv() {
    const headers = ['transaction_id', 'timestamp', 'user_id', 'merchant_id', 'amount', 'fraud_probability', 'risk_level', 'status'];
    const csv = [
      headers.join(','),
      ...rows.map((r) => headers.map((h) => JSON.stringify((r as any)[h] ?? '')).join(','))
    ].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'aegis_transactions.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  async function inspectRow(row: TxnRow) {
    activeRow = row;
    inspectOpen = true;
    explanation = null;
    try {
      explanation = await apiFetch(`/api/v1/explain/${row.transaction_id}`);
    } catch {
      explanation = { natural_language_explanation: 'Explanation unavailable for archived synthetic row.', shap: { contributions: [] } };
    }
  }

  onMount(fetchTransactions);
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-4">
    <div>
      <h1>Transaction Explorer</h1>
      <p class="text-sm text-[#94A3B8] mt-1">{total.toLocaleString()} scored records in investigation log</p>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      <button
        type="button"
        onclick={() => batchAction('APPROVED')}
        class="aegis-btn px-3 py-2 rounded-lg bg-[#22C55E]/15 text-[#22C55E] border border-[#22C55E]/30 text-xs font-medium"
      >
        Batch Approve ({selectedIds.length})
      </button>
      <button
        type="button"
        onclick={() => batchAction('ASSIGNED')}
        class="aegis-btn px-3 py-2 rounded-lg bg-violet/20 text-[#A78BFA] border border-violet/40 text-xs font-medium"
      >
        Assign to {analystName}
      </button>
      <button
        type="button"
        onclick={exportCsv}
        class="aegis-btn px-3 py-2 rounded-lg bg-elevated text-[#F8FAFC] border border-white/10 text-xs font-medium"
      >
        Export CSV
      </button>
    </div>
  </div>

  <div class="aegis-card p-4 grid grid-cols-1 md:grid-cols-5 gap-3">
    <input
      bind:value={search}
      placeholder="Search txn, user, merchant..."
      class="md:col-span-2 px-3 py-2 rounded-lg bg-abyss border border-white/10 text-sm text-white placeholder-[#64748B]"
    />
    <select
      bind:value={riskFilter}
      class="px-3 py-2 rounded-lg bg-abyss border border-white/10 text-sm text-white"
    >
      <option value="">All Risk Levels</option>
      <option value="CRITICAL">CRITICAL</option>
      <option value="HIGH">HIGH</option>
      <option value="MEDIUM">MEDIUM</option>
      <option value="LOW">LOW</option>
    </select>
    <input
      bind:value={minAmount}
      type="number"
      placeholder="Min amount ($)"
      class="px-3 py-2 rounded-lg bg-abyss border border-white/10 text-sm text-white placeholder-[#64748B]"
    />
    <button
      type="button"
      onclick={fetchTransactions}
      class="aegis-btn px-4 py-2 rounded-lg bg-violet hover:bg-violet-dark text-sm font-medium text-white"
    >
      Apply Filters
    </button>
  </div>

  <DataTable {rows} {selectedIds} onToggleSelect={toggleSelect} onInspect={inspectRow} />
</div>

<Modal
  open={inspectOpen}
  title={activeRow ? `Investigation: ${activeRow.transaction_id}` : 'Transaction Detail'}
  onClose={() => (inspectOpen = false)}
>
  {#if activeRow}
    <div class="space-y-4">
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
        <div class="p-3 rounded-lg bg-abyss border border-white/10">
          <div class="text-[#64748B]">USER</div>
          <div class="font-mono text-[#F8FAFC] mt-1">{activeRow.user_id}</div>
        </div>
        <div class="p-3 rounded-lg bg-abyss border border-white/10">
          <div class="text-[#64748B]">MERCHANT</div>
          <div class="font-mono text-[#F8FAFC] mt-1">{activeRow.merchant_id}</div>
        </div>
        <div class="p-3 rounded-lg bg-abyss border border-white/10">
          <div class="text-[#64748B]">AMOUNT</div>
          <div class="font-mono text-[#F8FAFC] mt-1">{formatUSD(activeRow.amount)}</div>
        </div>
        <div class="p-3 rounded-lg bg-abyss border border-white/10">
          <div class="text-[#64748B]">RISK TIER</div>
          <div class={`inline-block mt-1 px-2 py-0.5 rounded border font-mono ${threatBadgeClass(activeRow.risk_level)}`}>
            {activeRow.risk_level}
          </div>
        </div>
      </div>

      {#if explanation}
        <div class="p-4 rounded-lg bg-abyss border border-violet/30">
          <div class="text-xs font-mono text-[#94A3B8]">NATURAL-LANGUAGE EXPLANATION</div>
          <p class="text-sm text-[#F8FAFC] mt-1">{explanation.natural_language_explanation}</p>
        </div>

        <SHAPForcePlot
          baseValue={explanation.shap?.base_value ?? 0}
          predictionProb={explanation.fraud_probability ?? activeRow.fraud_probability}
          contributions={explanation.shap?.contributions ?? []}
        />

        {#if explanation.similar_historical_frauds?.similar_count > 0}
          <div class="p-3 rounded-lg bg-abyss border border-white/10 text-xs">
            <span class="text-[#94A3B8]">Similar Historical Frauds: </span>
            <span class="font-mono text-[#F8FAFC]">
              {explanation.similar_historical_frauds.similar_count} matches
              ({explanation.similar_historical_frauds.nearest_ids.join(', ')})
            </span>
          </div>
        {/if}
      {/if}
    </div>
  {/if}
</Modal>
