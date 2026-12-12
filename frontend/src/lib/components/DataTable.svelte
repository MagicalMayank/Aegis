<script lang="ts">
  import { formatUSD, threatBadgeClass } from '$lib/utils/api';

  export interface TxnRow {
    transaction_id: string;
    timestamp: string;
    user_id: string;
    merchant_id: string;
    merchant_category: string;
    amount: number;
    fraud_probability: number;
    risk_level: string;
    status: string;
    assigned_analyst?: string | null;
  }

  interface Props {
    rows: TxnRow[];
    selectedIds: string[];
    onToggleSelect: (id: string) => void;
    onInspect: (row: TxnRow) => void;
  }

  let { rows = [], selectedIds = [], onToggleSelect, onInspect }: Props = $props();
</script>

<div class="aegis-card overflow-hidden">
  <div class="overflow-x-auto">
    <table class="w-full text-left text-sm">
      <thead class="bg-abyss text-xs uppercase tracking-wider text-[#94A3B8] border-b border-white/10">
        <tr>
          <th class="p-3 w-10"></th>
          <th class="p-3">Transaction ID</th>
          <th class="p-3">Timestamp</th>
          <th class="p-3">User / Merchant</th>
          <th class="p-3">Amount</th>
          <th class="p-3">Risk</th>
          <th class="p-3">Status</th>
          <th class="p-3 text-right">Action</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-white/5">
        {#each rows as row (row.transaction_id)}
          <tr class="hover:bg-elevated/60 transition">
            <td class="p-3">
              <input
                type="checkbox"
                checked={selectedIds.includes(row.transaction_id)}
                onchange={() => onToggleSelect(row.transaction_id)}
                class="rounded border-white/20 bg-abyss accent-[#8B5CF6]"
              />
            </td>
            <td class="p-3 font-mono text-xs text-[#F8FAFC]">{row.transaction_id}</td>
            <td class="p-3 font-mono text-xs text-[#94A3B8]">{row.timestamp.slice(0, 19).replace('T', ' ')}</td>
            <td class="p-3 text-xs">
              <div class="text-[#F8FAFC]">{row.user_id} → {row.merchant_id}</div>
              <div class="text-[#64748B]">{row.merchant_category}</div>
            </td>
            <td class="p-3 font-mono font-semibold text-[#F8FAFC]">{formatUSD(row.amount)}</td>
            <td class="p-3">
              <span class={`text-xs font-mono px-2 py-0.5 rounded border ${threatBadgeClass(row.risk_level)}`}>
                {row.risk_level} ({(row.fraud_probability * 100).toFixed(1)}%)
              </span>
            </td>
            <td class="p-3 font-mono text-xs text-[#94A3B8]">
              {row.status}{row.assigned_analyst ? ` · ${row.assigned_analyst}` : ''}
            </td>
            <td class="p-3 text-right">
              <button
                type="button"
                onclick={() => onInspect(row)}
                class="aegis-btn px-3 py-1 rounded-md text-xs font-medium bg-violet/20 text-[#A78BFA] border border-violet/40 hover:bg-violet/30"
              >
                Inspect SHAP
              </button>
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
</div>
