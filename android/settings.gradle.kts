// Google's mirror of Maven Central is asked before Maven Central itself: on 15 Dec 2026 repo.maven.apache.org answered the shared
// build runners with 429 Too Many Requests and the build stopped before it compiled anything
val centralMirror = "https://maven-central.storage-download.googleapis.com/maven2/"

pluginManagement {
    repositories {
        google()
        maven { url = uri("https://maven-central.storage-download.googleapis.com/maven2/") }
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        maven { url = uri(centralMirror) }
        mavenCentral()
    }
}

rootProject.name = "Tarazu"
include(":app")
