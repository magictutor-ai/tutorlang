/**
 */

import {
  CIRCLE_AREA_TUTOR_ID,
  CIRCLE_AREA_TUTOR_SOURCE,
  CIRCLE_AREA_TUTOR_TITLE,
} from "./circle-area-tutor";
import {
  CUBE_SECTION_TUTOR_ID,
  CUBE_SECTION_TUTOR_SOURCE,
  CUBE_SECTION_TUTOR_TITLE,
} from "./cube-section-tutor";
import {
  FREEFALL_TUTOR_ID,
  FREEFALL_TUTOR_SOURCE,
  FREEFALL_TUTOR_TITLE,
} from "./freefall-tutor";
import {
  PYTHAGOREAN_TUTOR_ID,
  PYTHAGOREAN_TUTOR_SOURCE,
  PYTHAGOREAN_TUTOR_TITLE,
} from "./pythagorean-tutor";
import {
  SINE_WAVE_TUTOR_ID,
  SINE_WAVE_TUTOR_SOURCE,
  SINE_WAVE_TUTOR_TITLE,
} from "./sine-wave-tutor";
import {
  THALES_TUTOR_ID,
  THALES_TUTOR_SOURCE,
  THALES_TUTOR_TITLE,
} from "./thales-tutor";
import {
  VECTORS_TUTOR_ID,
  VECTORS_TUTOR_SOURCE,
  VECTORS_TUTOR_TITLE,
} from "./vectors-tutor";

export interface TutorLessonEntry {
  readonly id: string;
  readonly title: string;
  readonly source: string;
}

export const thalesTutorLesson: TutorLessonEntry = {
  id: THALES_TUTOR_ID,
  title: THALES_TUTOR_TITLE,
  source: THALES_TUTOR_SOURCE,
};

export const freefallTutorLesson: TutorLessonEntry = {
  id: FREEFALL_TUTOR_ID,
  title: FREEFALL_TUTOR_TITLE,
  source: FREEFALL_TUTOR_SOURCE,
};

export const circleAreaTutorLesson: TutorLessonEntry = {
  id: CIRCLE_AREA_TUTOR_ID,
  title: CIRCLE_AREA_TUTOR_TITLE,
  source: CIRCLE_AREA_TUTOR_SOURCE,
};

export const pythagoreanTutorLesson: TutorLessonEntry = {
  id: PYTHAGOREAN_TUTOR_ID,
  title: PYTHAGOREAN_TUTOR_TITLE,
  source: PYTHAGOREAN_TUTOR_SOURCE,
};

export const sineWaveTutorLesson: TutorLessonEntry = {
  id: SINE_WAVE_TUTOR_ID,
  title: SINE_WAVE_TUTOR_TITLE,
  source: SINE_WAVE_TUTOR_SOURCE,
};

export const cubeSectionTutorLesson: TutorLessonEntry = {
  id: CUBE_SECTION_TUTOR_ID,
  title: CUBE_SECTION_TUTOR_TITLE,
  source: CUBE_SECTION_TUTOR_SOURCE,
};

export const vectorsTutorLesson: TutorLessonEntry = {
  id: VECTORS_TUTOR_ID,
  title: VECTORS_TUTOR_TITLE,
  source: VECTORS_TUTOR_SOURCE,
};

export const TUTOR_LESSON_REGISTRY: readonly TutorLessonEntry[] = [
  thalesTutorLesson,
  freefallTutorLesson,
  circleAreaTutorLesson,
  pythagoreanTutorLesson,
  sineWaveTutorLesson,
  cubeSectionTutorLesson,
  vectorsTutorLesson,
];

export {
  CIRCLE_AREA_TUTOR_ID,
  CIRCLE_AREA_TUTOR_SOURCE,
  CIRCLE_AREA_TUTOR_TITLE,
  CUBE_SECTION_TUTOR_ID,
  CUBE_SECTION_TUTOR_SOURCE,
  CUBE_SECTION_TUTOR_TITLE,
  FREEFALL_TUTOR_ID,
  FREEFALL_TUTOR_SOURCE,
  FREEFALL_TUTOR_TITLE,
  PYTHAGOREAN_TUTOR_ID,
  PYTHAGOREAN_TUTOR_SOURCE,
  PYTHAGOREAN_TUTOR_TITLE,
  SINE_WAVE_TUTOR_ID,
  SINE_WAVE_TUTOR_SOURCE,
  SINE_WAVE_TUTOR_TITLE,
  THALES_TUTOR_ID,
  THALES_TUTOR_SOURCE,
  THALES_TUTOR_TITLE,
  VECTORS_TUTOR_ID,
  VECTORS_TUTOR_SOURCE,
  VECTORS_TUTOR_TITLE,
};
