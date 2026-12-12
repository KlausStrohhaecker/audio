#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>

#include "convolve.h"

#define VERSION " -- convolve V1.0 -- \n"

static int bannerShown;

static void error(char const *const format, ...)
{
  fflush(stdout);
  if (!bannerShown)
    fprintf(stderr, VERSION);
  bannerShown = 1;
  va_list ap;
  va_start(ap, format);
  vfprintf(stderr, format, ap);
  va_end(ap);
  putc('\n', stderr);
  fflush(stderr);
}

static void usage(void)
{
  fprintf(stderr,
          " Usage: convolve  [-q]  <signal-file-1>  <signal-file-2>  <output-file>\n"
          "  file format for all is 'plain array of double' (8 bytes per value)\n"
          "  -q : quiet operation\n");
}

static FILE *signalFile;
static FILE *kernelFile;
static FILE *outputFile;

static unsigned ReadSignal(double buffer[], unsigned nElem)
{
  return fread(buffer, sizeof(buffer[0]), nElem, signalFile);
}

static unsigned ReadKernel(double buffer[], unsigned nElem)
{
  return fread(buffer, sizeof(buffer[0]), nElem, kernelFile);
}

static unsigned WriteOutput(double const buffer[], unsigned nElem)
{
  return fwrite(buffer, sizeof(buffer[0]), nElem, outputFile);
}

// opens a file for reading and returns its size in number of doubles, or 0 on error
static long openInput(FILE **file, char const *const fileName, char const *const what)
{
  *file = fopen(fileName, "rb");
  if (NULL == *file)
  {
    error(" Could not open %s file '%s'", what, fileName);
    return 0;
  }

  long size = -1;
  if (fseek(*file, 0L, SEEK_END) == 0)
    size = ftell(*file);
  rewind(*file);

  if (size < 2 * (long) sizeof(double) || (size % sizeof(double)) != 0)
  {
    error(" Wrong %s file size %li bytes (must be at least 2 values and a multiple of %zu)",
          what, size, sizeof(double));
    return 0;
  }
  return size / sizeof(double);
}

static void closeFiles(void)
{
  if (signalFile)
    fclose(signalFile);
  if (kernelFile)
    fclose(kernelFile);
  if (outputFile)
    fclose(outputFile);
}

int main(int argc, char *argv[])
{
  verbose = 1;
  if (argc == 5)
  {
    if (strcmp(argv[1], "-q") != 0)
    {
      error(" Unknown option '%s'", argv[1]);
      usage();
      return 3;
    }
    verbose = 0;
    argv++;
    argc--;
  }

  if (argc != 4)
  {
    error(" Wrong number of arguments!");
    usage();
    return 3;
  }

  char const *const signalFileName = argv[1];
  char const *const kernelFileName = argv[2];
  char const *const outputFileName = argv[3];
  if (verbose)
  {
    printf(VERSION);
    bannerShown = 1;
  }

  int ret = 3;

  long const signalSize = openInput(&signalFile, signalFileName, "signal-1");
  if (signalSize == 0)
    goto _exit;

  long const kernelSize = openInput(&kernelFile, kernelFileName, "signal-2");
  if (kernelSize == 0)
    goto _exit;

  outputFile = fopen(outputFileName, "wb");
  if (NULL == outputFile)
  {
    error(" Could not open output file for writing '%s'", outputFileName);
    goto _exit;
  }

  if (CONV_setupConvolution(signalSize, kernelSize, ReadSignal, ReadKernel, WriteOutput) <= 0)
  {
    error(" Could not set up convolution (out of memory)");
    goto _exit;
  }

  if (CONV_doConvolution() <= 0)
  {
    error(" Could not process convolution (file read/write error)");
    goto _exit;
  }

  ret = 0;

_exit:
  CONV_endConvolution();
  closeFiles();
  return ret;
}
