<script setup>
import { computed } from 'vue'

const props = defineProps({
  models: { type: Array, default: () => [] },
  modelValue: { type: String, default: '' }
})
const emit = defineEmits(['update:modelValue'])

const selected = computed(
  () => props.models.find((item) => item.id === props.modelValue) || props.models[0]
)

function pick(item) {
  if (item.available === false) return
  emit('update:modelValue', item.id)
}

function percent(value) {
  return value == null ? '待测' : `${(value * 100).toFixed(1)}%`
}
</script>

<template>
  <div class="model-picker">
    <div class="model-chips">
      <button
        v-for="item in models"
        :key="item.id"
        type="button"
        class="model-chip"
        :class="{ active: item.id === modelValue, disabled: item.available === false }"
        :disabled="item.available === false"
        @click="pick(item)"
      >
        {{ item.name }}
      </button>
    </div>

    <div v-if="selected" class="model-desc">
      <div class="model-desc-head">
        <strong>{{ selected.name }}</strong>
        <span class="model-accuracy">{{ percent(selected.accuracy) }}</span>
        <span class="model-tag">{{ selected.tag }}</span>
      </div>
      <p>{{ selected.desc }}</p>
    </div>
  </div>
</template>
