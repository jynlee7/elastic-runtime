// Referee probe for the Stage 2 arena. Every warm path is timed through touching each page
// of the mapping, so the rate is what a reader of the mapping pays. Non-cold trials are rejected.
// Each trial: write a fresh 1 GiB file with F_NOCACHE,
// require mincore residency 0, warm it one way, then try one eviction and report residency
// and system free pages before / after / +500 ms.
#include <fcntl.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#define SZ (1UL<<30)
#define CH (8UL<<20)
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec/1e9;}
static void die(const char*what){perror(what);exit(1);}
static long freepg(void){vm_statistics64_data_t v;mach_msg_type_number_t c=HOST_VM_INFO64_COUNT;host_statistics64(mach_host_self(),HOST_VM_INFO64,(host_info64_t)&v,&c);return (long)v.free_count-(long)v.speculative_count;}
static double resident(int fd){void*m=mmap(0,SZ,PROT_READ,MAP_SHARED,fd,0);if(m==MAP_FAILED)die("mmap");size_t n=SZ/16384;char*v=malloc(n);if(mincore(m,SZ,v))die("mincore");size_t r=0;for(size_t i=0;i<n;i++)r+=v[i]&1;free(v);munmap(m,SZ);return (double)r/n;}
static void mk(const char*p){int fd=open(p,O_RDWR|O_CREAT|O_TRUNC,0600);if(fd<0)die("open");if(fcntl(fd,F_NOCACHE,1))die("F_NOCACHE");char*b=malloc(CH);for(size_t i=0;i<CH;i++)b[i]=(char)(i*131+7);for(size_t o=0;o<SZ;o+=CH){b[0]=(char)o;if(pwrite(fd,b,CH,o)!=(ssize_t)CH)die("pwrite");}if(fsync(fd))die("fsync");free(b);close(fd);}
int main(void){const char*warm[]={"fault","pread8M","rdadvise8M"};const char*evict[]={"none","dontneed","ms_invalidate","munmap"};
 char*b=malloc(CH);
 for(int rep=0;rep<2;rep++)for(int w=0;w<3;w++)for(int e=0;e<4;e++){
  char p[64];snprintf(p,64,"t%d%d%d.bin",rep,w,e);mk(p);int fd=open(p,O_RDONLY);
  double r0=resident(fd);
  if(r0>0.0){printf("rep%d %s/%s: rejected, file not cold (%.2f resident)\n",rep,warm[w],evict[e],r0);close(fd);unlink(p);continue;}
  char*m=mmap(0,SZ,PROT_READ,MAP_SHARED,fd,0);if(m==MAP_FAILED)die("mmap");volatile char s=0;double t=now();
  if(w==0){for(size_t o=0;o<SZ;o+=16384)s+=m[o];}
  else if(w==1){for(size_t o=0;o<SZ;o+=CH)if(pread(fd,b,CH,o)!=(ssize_t)CH)die("pread"); for(size_t o=0;o<SZ;o+=16384)s+=m[o];}
  else {for(size_t o=0;o<SZ;o+=CH){struct radvisory ra={.ra_offset=o,.ra_count=CH};if(fcntl(fd,F_RDADVISE,&ra))die("F_RDADVISE");} for(size_t o=0;o<SZ;o+=16384)s+=m[o];}
  double gibs=1.0/(now()-t);double r1=resident(fd);long f0=freepg();
  if(e==1){if(madvise(m,SZ,MADV_DONTNEED))die("madvise");}else if(e==2){if(msync(m,SZ,MS_INVALIDATE))die("msync");}else if(e==3){if(munmap(m,SZ))die("munmap");m=0;}
  long f1=freepg();double r2=resident(fd);usleep(500000);long f2=freepg();double r3=resident(fd);
  printf("rep%d warm=%-10s %.2f GiB/s cold=%.2f warm_res=%.2f | evict=%-13s res_after=%.2f res_500ms=%.2f dfree_0=%+5ld dfree_500=%+5ld MiB\n",
   rep,warm[w],gibs,r0,r1,evict[e],r2,r3,(f1-f0)*16384/1048576,(f2-f0)*16384/1048576);fflush(stdout);
  if(m)munmap(m,SZ);close(fd);unlink(p);}
 return 0;}
