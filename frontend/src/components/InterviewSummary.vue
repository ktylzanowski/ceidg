<script setup>
defineProps({
  description: { type: String, required: true },
  history: { type: Array, required: true },
  loading: Boolean,
})
defineEmits(['edit'])
</script>

<template>
  <section class="summary" aria-label="Podsumowanie wywiadu">
    <div class="row">
      <div><h3>Opis działalności</h3><p>{{ description }}</p></div>
      <button type="button" class="link" :disabled="loading" @click="$emit('edit', -1)">Edytuj opis</button>
    </div>
    <div v-for="(row, i) in history" :key="row.turn.question.id" class="row">
      <div><h3>{{ row.turn.question.text }}</h3><p>{{ row.answer }}</p></div>
      <button type="button" class="link" :disabled="loading"
        :aria-label="'Edytuj odpowiedź na pytanie ' + (i + 1)" @click="$emit('edit', i)">Edytuj</button>
    </div>
    <p v-if="history.length" class="hint">Edycja rozpocznie analizę od wybranego miejsca.</p>
  </section>
</template>

<style scoped>
.summary { margin-top: 20px; padding: 0 20px; background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; }
.row { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; padding: 16px 0; }
.row + .row { border-top: 1px solid #e5e7eb; }
.row div { overflow-wrap: anywhere; }
h3 { font-size: .88rem; font-weight: 600; color: #52596b; margin-bottom: 4px; }
p { white-space: pre-wrap; }
button { flex-shrink: 0; }
.hint { font-size: .85rem; color: #52596b; padding-bottom: 14px; }
</style>
