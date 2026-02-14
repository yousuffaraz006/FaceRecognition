from django.contrib import admin
from .models import Person, PersonImage, DetectionLog


class PersonImageInline(admin.TabularInline):
    model = PersonImage
    extra = 1
    readonly_fields = ('uploaded_at',)


@admin.register(Person)
class PersonAdmin(admin.ModelAdmin):
    list_display = ('name', 'image_count', 'created_at')
    list_filter = ('created_at',)
    search_fields = ('name',)
    readonly_fields = ('created_at',)
    inlines = [PersonImageInline]
    
    def image_count(self, obj):
        return obj.images.count()
    image_count.short_description = 'Images'


@admin.register(PersonImage)
class PersonImageAdmin(admin.ModelAdmin):
    list_display = ('person', 'uploaded_at')
    list_filter = ('person', 'uploaded_at')
    search_fields = ('person__name',)
    readonly_fields = ('uploaded_at',)


@admin.register(DetectionLog)
class DetectionLogAdmin(admin.ModelAdmin):
    list_display = ('person', 'confidence', 'detected_at', 'was_new_user')
    list_filter = ('was_new_user', 'detected_at')
    search_fields = ('person__name',)
    readonly_fields = ('detected_at',)