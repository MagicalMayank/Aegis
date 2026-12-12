<script lang="ts">
  import { Tween } from 'svelte/motion';
  import { cubicOut } from 'svelte/easing';

  interface Props {
    label: string;
    value: number;
    prefix?: string;
    suffix?: string;
    decimals?: number;
    delta?: string;
    sparkline?: number[];
    accent?: string;
  }

  let {
    label,
    value,
    prefix = '',
    suffix = '',
    decimals = 0,
    delta = '',
    sparkline = [18, 22, 19, 28, 25, 34, 31],
    accent = '#8B5CF6'
  }: Props = $props();

  const tweened = new Tween(0, { duration: 1500, easing: cubicOut });

  $effect(() => {
    tweened.set(value);
  });

  const formatted = $derived(
    `${prefix}${tweened.current.toLocaleString('en-US', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    })}${suffix}`
  );

  const sparkPath = $derived.by(() => {
    if (!sparkline.length) return '';
    const min = Math.min(...sparkline);
    const max = Math.max(...sparkline);
    const span = Math.max(max - min, 1e-6);
    const w = 120;
    const h = 34;
    return sparkline
      .map((v, i) => {
        const x = (i / Math.max(sparkline.length - 1, 1)) * w;
        const y = h - ((v - min) / span) * (h - 6) - 3;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  });
</script>

<div class="aegis-card p-5 flex flex-col justify-between gap-3">
  <div class="flex items-center justify-between gap-2">
    <span class="metric-label">{label}</span>
    {#if delta}
      <span class="text-xs font-mono px-2 py-0.5 rounded bg-elevated text-[#A78BFA]">{delta}</span>
    {/if}
  </div>
  <div class="flex items-end justify-between gap-3">
    <div class="metric-value text-[#F8FAFC]">{formatted}</div>
    <svg width="120" height="34" class="shrink-0 overflow-visible" aria-hidden="true">
      <path d={sparkPath} fill="none" stroke={accent} stroke-width="2" stroke-linecap="round" />
    </svg>
  </div>
</div>
