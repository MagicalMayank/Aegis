<script lang="ts">
  import { formatUSD, threatBadgeClass } from '$lib/utils/api';

  export interface StreamTxn {
    transaction_id: string;
    timestamp: string;
    user_id: string;
    merchant_id: string;
    merchant_category: string;
    amount: number;
    fraud_probability: number;
    risk_level: string;
  }

  interface Props {
    items: StreamTxn[];
    onSelect?: (txn: StreamTxn) => void;
  }

  let { items = [], onSelect }: Props = $props();
</script>

<div class="aegis-card p-5 flex flex-col gap-3">
  <div class="flex items-center justify-between">
    <div>
      <h3>Live Transaction Stream</h3>
      <p class="text-xs text-[#64748B]">Real-time calibrated risk scoring feed</p>
    </div>
    <span class="inline-flex items-center gap-1.5 text-xs font-mono text-[#22C55E]">
      <span class="w-2 h-2 rounded-full bg-[#22C55E] animate-pulse"></span>
      STREAMING
    </span>
  </div>

  <div class="space-y-2 max-h-[380px] overflow-y-auto pr-1">
    {#each items as item (item.transaction_id + item.timestamp)}
      <button
        type="button"
        onclick={() => onSelect?.(item)}
        class="stream-item w-full text-left p-3 rounded-lg bg-abyss border border-white/5 hover:border-violet/40 transition flex items-center justify-between gap-3"
      >
        <div class="min-w-0">
          <div class="flex items-center gap-2">
            <span class="font-mono text-xs text-[#F8FAFC] truncate">{item.transaction_id}</span>
            <span class={`text-[11px] font-mono px-2 py-0.5 rounded border ${threatBadgeClass(item.risk_level)}`}>
              {item.risk_level}
            </span>
          </div>
          <div class="text-xs text-[#94A3B8] mt-1 truncate">
            {item.user_id} → {item.merchant_id} · {item.merchant_category}
          </div>
        </div>
        <div class="text-right shrink-0">
          <div class="font-mono text-sm font-semibold text-[#F8FAFC]">{formatUSD(item.amount)}</div>
          <div class="font-mono text-xs text-[#94A3B8]">{(item.fraud_probability * 100).toFixed(1)}%</div>
        </div>
      </button>
    {/each}
  </div>
</div>
