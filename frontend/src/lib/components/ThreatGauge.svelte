<script lang="ts">
  import { Tween } from 'svelte/motion';
  import { cubicOut } from 'svelte/easing';

  interface Props {
    score: number;
    label?: string;
  }

  let { score = 0, label = 'Global Threat Index' }: Props = $props();

  const tweenedScore = new Tween(0, { duration: 800, easing: cubicOut });
  $effect(() => {
    tweenedScore.set(Math.max(0, Math.min(100, score)));
  });

  const radius = 78;
  const circumference = Math.PI * radius;
  const strokeOffset = $derived(circumference * (1 - tweenedScore.current / 100));

  const gaugeColor = $derived.by(() => {
    if (tweenedScore.current >= 75) return '#EF4444';
    if (tweenedScore.current >= 50) return '#F97316';
    if (tweenedScore.current >= 25) return '#EAB308';
    return '#22C55E';
  });

  const tierText = $derived.by(() => {
    if (tweenedScore.current >= 75) return 'CRITICAL';
    if (tweenedScore.current >= 50) return 'ELEVATED';
    if (tweenedScore.current >= 25) return 'GUARDED';
    return 'NOMINAL';
  });
</script>

<div class="aegis-card p-5 flex flex-col items-center justify-center">
  <span class="metric-label mb-2">{label}</span>
  <svg viewBox="0 0 200 120" class="w-56 h-32">
    <path
      d="M 22 102 A 78 78 0 0 1 178 102"
      fill="none"
      stroke="#22222F"
      stroke-width="14"
      stroke-linecap="round"
    />
    <path
      d="M 22 102 A 78 78 0 0 1 178 102"
      fill="none"
      stroke={gaugeColor}
      stroke-width="14"
      stroke-linecap="round"
      stroke-dasharray={circumference}
      stroke-dashoffset={strokeOffset}
    />
    <text
      x="100"
      y="88"
      text-anchor="middle"
      class="font-mono font-bold fill-[#F8FAFC]"
      font-size="30"
    >
      {Math.round(tweenedScore.current)}
    </text>
    <text
      x="100"
      y="108"
      text-anchor="middle"
      class="font-mono fill-[#94A3B8]"
      font-size="11"
      letter-spacing="2"
    >
      {tierText}
    </text>
  </svg>
</div>
