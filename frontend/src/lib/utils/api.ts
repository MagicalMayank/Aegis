export const API_BASE = import.meta.env.VITE_API_URL || '';

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export function threatColor(level: string): string {
  switch (level.toUpperCase()) {
    case 'CRITICAL':
      return '#EF4444';
    case 'HIGH':
      return '#F97316';
    case 'MEDIUM':
      return '#EAB308';
    case 'LOW':
      return '#22C55E';
    default:
      return '#3B82F6';
  }
}

export function threatBadgeClass(level: string): string {
  switch (level.toUpperCase()) {
    case 'CRITICAL':
      return 'bg-[#EF4444]/15 text-[#EF4444] border-[#EF4444]/40';
    case 'HIGH':
      return 'bg-[#F97316]/15 text-[#F97316] border-[#F97316]/40';
    case 'MEDIUM':
      return 'bg-[#EAB308]/15 text-[#EAB308] border-[#EAB308]/40';
    case 'LOW':
      return 'bg-[#22C55E]/15 text-[#22C55E] border-[#22C55E]/40';
    default:
      return 'bg-[#3B82F6]/15 text-[#3B82F6] border-[#3B82F6]/40';
  }
}

export function formatUSD(val: number): string {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 2
  }).format(val);
}
