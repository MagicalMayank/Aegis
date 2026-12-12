import { writable } from 'svelte/store';

export interface ToastMessage {
  id: string;
  title: string;
  kind: 'info' | 'success' | 'warning' | 'error';
}

function createToastStore() {
  const { subscribe, update } = writable<ToastMessage[]>([]);

  function push(title: string, kind: ToastMessage['kind'] = 'info', durationMs = 3500) {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    update((items) => [...items, { id, title, kind }]);
    setTimeout(() => {
      update((items) => items.filter((t) => t.id !== id));
    }, durationMs);
  }

  function dismiss(id: string) {
    update((items) => items.filter((t) => t.id !== id));
  }

  return { subscribe, push, dismiss };
}

export const toasts = createToastStore();
