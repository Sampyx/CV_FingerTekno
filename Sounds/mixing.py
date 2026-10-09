import pygame  # type: ignore[import-not-found]


def start_loop(sound_file):
    pygame.mixer.init()
    pygame.mixer.music.load(sound_file)
    pygame.mixer.music.play(-1)  # -1 means loop indefinitely
    
def stop_loop():
    pygame.mixer.music.stop()
    