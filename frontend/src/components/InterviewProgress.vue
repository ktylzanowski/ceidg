<script setup>
defineProps({
  step: { type: Number, required: true },
  maxSteps: { type: Number, required: true },
})
</script>

<template>
  <div class="progress">
    Pytanie {{ step }} z maksymalnie {{ maxSteps }}
    <div class="track" aria-hidden="true">
      <span v-for="i in maxSteps" :key="i" :class="{ active: i <= step }" />
    </div>
  </div>
</template>

<style scoped>
.progress { color: #4338ca; font-size: .9rem; font-weight: 600; }
.track { display: flex; gap: 6px; margin-top: 10px; }
.track span { flex: 1; background: #e5e7eb; height: 5px; border-radius: 4px; }
.track .active { background: #4f46e5; }
</style>
