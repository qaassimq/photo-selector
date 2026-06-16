// Material Design 3 theme tokens (plan §4.2).
// Seed color #4F46E5 (indigo) → primary/secondary/tertiary roles, light + dark.

export const md3Light = {
  dark: false,
  colors: {
    primary: '#4F46E5',
    'on-primary': '#FFFFFF',
    'primary-container': '#E0E0FF',
    'on-primary-container': '#06006C',
    secondary: '#5B5D72',
    'secondary-container': '#E0E1F9',
    tertiary: '#75546F',
    'tertiary-container': '#FFD7F4',
    surface: '#FFFBFF',
    'on-surface': '#1B1B1F',
    'surface-variant': '#E4E1EC',
    'on-surface-variant': '#46464F',
    background: '#FFFBFF',
    error: '#BA1A1A',
    'on-error': '#FFFFFF',
    success: '#2E7D32',
    warning: '#ED6C02',
    outline: '#777680',
  },
}

export const md3Dark = {
  dark: true,
  colors: {
    primary: '#BFC2FF',
    'on-primary': '#1B1B8F',
    'primary-container': '#3700B3',
    'on-primary-container': '#E0E0FF',
    secondary: '#C4C5DD',
    'secondary-container': '#434659',
    tertiary: '#E3BADA',
    'tertiary-container': '#5B3D57',
    surface: '#121316',
    'on-surface': '#E4E1E6',
    'surface-variant': '#46464F',
    'on-surface-variant': '#C7C5D0',
    background: '#121316',
    error: '#FFB4AB',
    'on-error': '#690005',
    success: '#81C784',
    warning: '#FFB74D',
    outline: '#918F9A',
  },
}
