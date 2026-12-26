#! /bin/sh
# ---------------------------------------------
# This script adds the version to the version-independent base image of the README splash.
#
# Input:  ./images/splash/*
# Output: ./images/splash_with_version.webp
# ---------------------------------------------

# --- check imagemagick version ---
echo "------ ImageMagick version info --------------------------------------------"
magick identify -version
echo "----------------------------------------------------------------------------"

# --- argument handling ---
DISPLAY_VERSION="$1"  # e.g. "v0.1.10" or "v0.1.11-dev"

# --- create splash ---
# The pixel offset places the version below the left edge of the title in the base image, so
# replacing the base image can require a new offset.
echo "Adding version info..."
magick -pointsize 128 -font "./images/splash/google_fonts_montserrat_bold.ttf" \
       "./images/splash/splash_without_version.webp" \
       -gravity NorthWest -fill "#FAFAFA" -annotate +1352+1395 "${DISPLAY_VERSION}" \
       -quality 85 -define webp:lossless=false \
       "./images/splash_with_version.webp"
