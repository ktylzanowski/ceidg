<script setup>
import { computed, ref } from 'vue'

const props = defineProps({
  question: { type: Object, required: true },
  initial: Object,
  loading: Boolean,
})
defineEmits(['answer', 'back'])

const multiple = props.question.type === 'multiple_choice'
const open = props.question.type === 'text'
const selected = ref(props.initial?.selected ?? (multiple ? [] : ''))
const custom = ref(props.initial?.custom ?? '')
const showCustom = computed(() => open || selected.value.includes('custom'))
const answer = computed(() => {
  const choices = multiple ? selected.value : [selected.value]
  const parts = choices.filter(value => value && value !== 'custom').map(i => props.question.options[i])
  if (showCustom.value) {
    if (!custom.value.trim()) return ''
    parts.push(custom.value.trim())
  }
  return parts.join(', ')
})
</script>

<template>
  <form @submit.prevent="answer && answer.length <= 500 && $emit('answer', { answer, selected, custom })">
    <fieldset :disabled="loading">
      <legend>{{ question.text }}</legend>
      <p v-if="multiple" class="hint">Możesz zaznaczyć kilka odpowiedzi.</p>
      <label v-for="(option, i) in question.options" :key="option" class="option">
        <input v-model="selected" :type="multiple ? 'checkbox' : 'radio'" name="choice" :value="String(i)">
        {{ option }}
      </label>
      <label v-if="!open && question.allow_custom_answer" class="option">
        <input v-model="selected" :type="multiple ? 'checkbox' : 'radio'" name="choice" value="custom">
        Inna odpowiedź
      </label>
      <label v-if="showCustom" class="custom">
        Twoja odpowiedź
        <textarea v-model="custom" maxlength="500" rows="3" required />
      </label>
      <p v-if="answer.length > 500" role="alert">Skróć łączną odpowiedź do 500 znaków.</p>
    </fieldset>
    <div class="actions">
      <button type="button" class="secondary" :disabled="loading" @click="$emit('back')">Wstecz</button>
      <button :disabled="loading || !answer || answer.length > 500">
        {{ loading ? 'Analizuję…' : 'Dalej' }}
      </button>
    </div>
  </form>
</template>

<style scoped>
fieldset { border: 0; min-width: 0; }
legend { font-size: 1.2rem; font-weight: 650; margin-bottom: 8px; overflow-wrap: anywhere; }
.hint { color: #52596b; font-size: .9rem; }
.option {
  display: flex; align-items: center; gap: 12px; margin-top: 10px;
  padding: 14px; border-radius: 8px; border: 1px solid #d0d5dd; cursor: pointer;
  overflow-wrap: anywhere;
}
.option:has(:checked) { border-color: #4f46e5; background: #f5f3ff; }
input { accent-color: #4f46e5; width: 18px; height: 18px; flex-shrink: 0; }
.custom { display: block; margin-top: 12px; }
textarea { margin-top: 8px; }
[role=alert] { color: #b91c1c; }
</style>
