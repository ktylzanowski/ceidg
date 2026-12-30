<script setup>
import { nextTick, ref } from 'vue'
import InterviewProgress from './components/InterviewProgress.vue'
import InterviewQuestion from './components/InterviewQuestion.vue'
import InterviewSummary from './components/InterviewSummary.vue'
import PkdCard from './components/PkdCard.vue'

const description = ref('')
const history = ref([])
const result = ref(null)
const draft = ref(null)
const loading = ref(false)
const error = ref('')
const descriptionField = ref(null)
const stepPanel = ref(null)

async function focusStep() {
  await nextTick()
  const target = result.value ? stepPanel.value : descriptionField.value
  target?.focus()
}

function edit(index) {
  if (loading.value) return
  error.value = ''
  draft.value = history.value[index] ?? null
  result.value = draft.value?.turn ?? null
  history.value = history.value.slice(0, Math.max(0, index))
  focusStep()
}

function reset() {
  description.value = ''
  edit(-1)
}

async function submit(answer) {
  if (loading.value || !description.value.trim()) return
  const next = answer ? [...history.value, { ...answer, turn: result.value }] : []
  error.value = ''
  loading.value = true
  try {
    const res = await fetch('/api/v1/interview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        main_description: description.value.trim(),
        history: next.map(row => ({
          id: row.turn.question.id,
          question: row.turn.question.text,
          answer: row.answer,
        })),
      }),
    })
    const data = await res.json().catch(() => null)
    if (!res.ok) {
      if (res.status === 429) error.value = 'Zbyt wiele zapytań. Spróbuj ponownie za minutę.'
      else if (data?.detail?.message) error.value = data.detail.message
      else if (res.status === 422) error.value = 'Sprawdź opis i odpowiedzi. Każde pole wymaga treści.'
      else error.value = 'Nie udało się przeprowadzić analizy. Spróbuj ponownie.'
      return
    }
    if (!['needs_clarification', 'recommended', 'no_match', 'manual_review'].includes(data?.status)) {
      throw new Error('Nieznany wynik wywiadu')
    }
    // Zapis dopiero po udanej odpowiedzi pozwala ponowić krok bez duplikowania historii.
    history.value = next
    draft.value = null
    result.value = data
  } catch {
    error.value = 'Nie udało się pobrać wyniku. Spróbuj ponownie.'
  } finally {
    loading.value = false
    if (!error.value) focusStep()
  }
}
</script>

<template>
  <main>
    <h1>PKD Recommender</h1>
    <p class="subtitle">Opisz działalność. Jeśli do wyboru kodów PKD potrzeba więcej informacji, AI zada do trzech pytań.</p>

    <form v-if="!result" class="panel" @submit.prevent="submit()">
      <label for="desc">Czym chcesz się zajmować w firmie?</label>
      <textarea id="desc" ref="descriptionField" v-model="description" rows="5" required
        maxlength="1000" :disabled="loading" aria-describedby="hint" @input="error = ''"
        placeholder="Np. Sprzedaję laptopy przez internet i dodatkowo zajmuję się ich naprawą." />
      <p id="hint" class="hint">Wskaż główną działalność. Pomiń dane osobowe i poufne.</p>
      <div class="actions">
        <button :disabled="loading || !description.trim()">{{ loading ? 'Analizuję…' : 'Znajdź kody PKD' }}</button>
      </div>
    </form>

    <template v-else>
      <section ref="stepPanel" class="panel" tabindex="-1" aria-label="Wynik analizy">
        <template v-if="result.status === 'needs_clarification'">
          <InterviewProgress :step="result.step" :max-steps="result.max_steps" />
          <InterviewQuestion :key="result.step" :question="result.question" :initial="draft"
            :loading="loading" @answer="submit" @back="edit(history.length - 1)" />
        </template>
        <template v-else-if="result.status === 'recommended'">
          <h2>Proponowane kody PKD</h2>
          <p v-if="result.low_confidence" class="warning">
            Niepewne dopasowanie. Doprecyzuj opis lub sprawdź propozycje w oficjalnej klasyfikacji PKD.
          </p>
          <PkdCard :pkd="result.main" main />
          <PkdCard v-for="pkd in result.additional" :key="pkd.code" :pkd="pkd" />
        </template>
        <template v-else>
          <h2>{{ result.status === 'no_match' ? 'Brak dopasowania' : 'Potrzebna weryfikacja' }}</h2>
          <p class="warning">{{ result.message }}</p>
        </template>
      </section>
    </template>

    <p v-if="loading" role="status" class="hint">Trwa analiza działalności…</p>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <template v-if="result">
      <InterviewSummary :description="description" :history="history" :loading="loading" @edit="edit" />
      <button class="link restart" :disabled="loading" @click="reset">Rozpocznij od nowa</button>
    </template>
  </main>
</template>

<style scoped>
main { max-width: 752px; margin: auto; padding: 48px 16px; }
h1 { font-size: 1.75rem; }
h2 { font-size: 1.25rem; }
.subtitle { margin: 6px 0 24px; color: #52596b; }
.panel {
  display: grid; grid-template-columns: minmax(0, 1fr); gap: 14px; padding: clamp(16px, 4vw, 28px);
  background: white; border-radius: 14px; border: 1px solid #e1e5ef;
  box-shadow: 0 4px 16px #222b5508;
}
.panel:focus { outline: none; }
label { font-weight: 600; }
.hint { color: #52596b; font-size: .9rem; }
[role=status], .restart { margin-top: 16px; }
.warning, .error { padding: 14px; border-radius: 8px; }
.warning { background: #fffbeb; color: #92400e; }
.error { margin-top: 16px; color: #991b1b; background: #fef2f2; }
</style>
