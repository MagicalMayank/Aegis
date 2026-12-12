<script lang="ts">
  interface Contribution {
    feature: string;
    value: number;
    shap_value: number;
    direction: string;
  }

  interface Props {
    baseValue?: number;
    predictionProb?: number;
    contributions: Contribution[];
  }

  let { baseValue = 0, predictionProb = 0, contributions = [] }: Props = $props();

  const maxAbs = $derived(
    Math.max(0.01, ...contributions.map((c) => Math.abs(c.shap_value)))
  );
</script>

<div class="bg-abyss rounded-lg p-4 border border-white/10 space-y-3">
  <div class="flex items-center justify-between text-xs font-mono text-[#94A3B8]">
    <span>SHAP Base Value: {baseValue.toFixed(3)}</span>
    <span class="text-[#F8FAFC]">Predicted Risk: {(predictionProb * 100).toFixed(1)}%</span>
  </div>

  <div class="space-y-2">
    {#each contributions as item}
      {@const widthPct = Math.min(100, (Math.abs(item.shap_value) / maxAbs) * 100)}
      {@const isRisk = item.shap_value >= 0}
      <div class="grid grid-cols-12 items-center gap-2 text-xs">
        <div class="col-span-5 truncate font-mono text-[#F8FAFC]" title={`${item.feature} = ${item.value}`}>
          {item.feature}
          <span class="text-[#64748B]">({Number(item.value).toFixed(2)})</span>
        </div>
        <div class="col-span-5 h-4 bg-elevated rounded overflow-hidden flex items-center">
          <div
            class="h-full rounded transition-all duration-300"
            style="width: {widthPct}%; background-color: {isRisk ? '#EF4444' : '#3B82F6'};"
          ></div>
        </div>
        <div class="col-span-2 text-right font-mono" style="color: {isRisk ? '#EF4444' : '#3B82F6'};">
          {isRisk ? '+' : ''}{item.shap_value.toFixed(3)}
        </div>
      </div>
    {/each}
  </div>
</div>
